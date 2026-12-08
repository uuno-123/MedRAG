# 封装向量数据库的常规操作
import os
import sys
import time
from typing import Optional, Dict, Any

try:
    from pymilvus import MilvusClient, MilvusException
except ImportError:  # 允许在未安装 pymilvus 的环境中导入本模块（如纯逻辑单元测试）
    MilvusClient = None  # type: ignore[assignment]

    class MilvusException(Exception):  # type: ignore[no-redef]
        """pymilvus 缺失时的占位异常类型，仅用于 except 语句。"""

import config

# 首先需要判断当前操作系统的环境是windows还是linux
if sys.platform == "win32":
    _orig_os_rename = os.rename

    # 重复构建向量数据库的时候，重新命名函数
    def _win_safe_rename(src, dst, *args, **kwargs):

        try:
            return _orig_os_rename(src, dst, *args, **kwargs)

        except OSError as e:
            # 判断文件已经存在
            if isinstance(e, FileExistsError) or getattr(e, "winerror", None) == 183:
                # 直接执行覆盖目标文件操作
                return os.replace(src, dst)
            # 遇到其他错误，直接抛出
            raise

    os.rename = _win_safe_rename


# 声明一个全局的Milvus实例
client: Optional[MilvusClient] = None
# 声明链接库文件的绝对路径
_current_dbpath: str=""


# 声明链接到milvus库文件
def connect(dbpath: str, force: bool = True) -> MilvusClient:
    # 全局声明
    global client, _current_dbpath

    # 初始化前面声明好的实例和路径
    dbpath = str(dbpath)

    # 被别的数据库占用着当前的Milvus实例
    if client is not None and (force or dbpath != _current_dbpath):
        try:
            #先关闭连接，释放db文件锁
            client.close()
        except Exception:
            pass

        client = None
        _current_dbpath =""


    if client is None:
        # 确保数据库文件的父目录存在（Milvus Lite 要求目录已存在）
        db_dir = os.path.dirname(dbpath)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        # 用指定的路径创建MilvusClient
        if MilvusClient is None:
            raise RuntimeError(
                "pymilvus 未安装，无法连接 Milvus；请先执行 pip install pymilvus"
            )
        client = MilvusClient(dbpath)

        _current_dbpath = dbpath

    return client


# 关闭连接，释放锁
def close() -> None:

    global  client, _current_dbpath

    if client is None:
        return

    try:
        client.close()
    except Exception:
        pass

    client = None
    _current_dbpath = ""

# 获取当前已有的MilvusClient
def get_client() -> Optional[MilvusClient]:
    return  client


# 创建向量数据库
def create_db(dbname: str) -> MilvusClient:

    return connect(config.DB_PATH / f"{dbname}.db")


# 切换到固定的向量数据库
def use_db(dbname: str) ->MilvusClient:
    return connect(config.DB_PATH / f"{dbname}.db")

# 插入数据
def insert(
        collection_name:str,
        rows: list[Dict[str, Any]],
        retries : int =5,
) -> Dict:

    # 指定最近捕获的异常
    last_err: Optional[Exception] = None

    for attempt in range(1, retries +1):
        try:

            return get_client().insert(collection_name=collection_name, data=rows)

        except MilvusException as e:
            last_err = e

            msg = str(e)

            retryable = (
                "WinError 183" in msg      # windows环境下文件已经存在
                or "当文件已存在时，无法创建文件" in msg
                or "manifest.json" in msg
            )

            if not retryable or attempt >= retries:
                raise

            wait = min(0.5 * attempt, 2.0)

            time.sleep(wait)

            if _current_dbpath:
                connect(_current_dbpath, force=True)

    raise last_err




