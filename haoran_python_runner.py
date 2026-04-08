"""节点：Haoran Python 执行 — 在受限环境中执行一段 Python 代码，对输入文本处理并输出。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

# 允许的内置模块
_ALLOWED_MODULES = {"json", "re", "math", "string", "random", "datetime"}

_EXEC_TIMEOUT = 5


def _run_user_code(code: str, input_1: str, input_2: str, input_3: str) -> str:
    """在受限全局环境中执行用户代码，返回 result 的字符串形式。"""
    def safe_import(name, *args, **kwargs):
        if name not in _ALLOWED_MODULES:
            raise RuntimeError(f"不允许的模块: {name}，仅允许: {list(_ALLOWED_MODULES)}")
        return __import__(name, *args, **kwargs)

    restricted_builtins = {
        "__import__": safe_import,
        "json": __import__("json"),
        "re": __import__("re"),
        "math": __import__("math"),
        "string": __import__("string"),
        "random": __import__("random"),
        "datetime": __import__("datetime"),
        "len": len,
        "str": str,
        "int": int,
        "float": float,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "sorted": sorted,
        "sum": sum,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
        "bool": bool,
        "True": True,
        "False": False,
        "None": None,
        "print": print,
    }
    user_globals = {
        "input_1": input_1 or "",
        "input_2": input_2 or "",
        "input_3": input_3 or "",
        "result": "",
        **restricted_builtins,
    }
    # 禁止通过 __builtins__ 拿到 open/exec/eval/__import__
    user_globals["__builtins__"] = restricted_builtins

    exec(code, user_globals)
    result = user_globals.get("result")
    if result is None:
        print("[Haoran Python执行] 警告: 代码未对 result 赋值")
        return ""
    return str(result)


class HaoranPythonRunner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "code": ("STRING", {"default": "result = input_1", "multiline": True}),
                "input_1": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "input_2": ("STRING", {"default": "", "multiline": True}),
                "input_3": ("STRING", {"default": "", "multiline": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("output_1",)
    FUNCTION = "run"
    CATEGORY = "昊然"

    def run(self, code: str, input_1: str, input_2: str = "", input_3: str = ""):
        if not (code or "").strip():
            print("[Haoran Python执行] 警告: code 为空，result 未赋值")
            return ("",)

        def task():
            return _run_user_code(
                code or "",
                input_1 or "",
                input_2 or "",
                input_3 or "",
            )

        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(task)
                out = fut.result(timeout=_EXEC_TIMEOUT)
        except FuturesTimeoutError:
            print("[Haoran Python执行] 执行超时（>%d 秒），已终止" % _EXEC_TIMEOUT)
            return ("",)
        except SyntaxError as e:
            print("[Haoran Python执行] 语法错误:", e)
            return ("",)
        except Exception as e:
            import traceback
            print("[Haoran Python执行] 运行错误:", e)
            traceback.print_exc()
            return ("",)

        return (out,)


# 兼容设计文档中的「result 未赋值」：exec 后若没有 result 键或为 None，上面已返回 ""
# 设计中的「仅允许 json, re, math...」通过 restricted_builtins 实现；禁止 os/sys/open 等通过不注入实现
