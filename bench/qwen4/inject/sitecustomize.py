"""仅 whole.py 的独立解释器及其 TP worker 可见。模块正常加载后才修改进程内对象。"""
import importlib.machinery
import os
import sys

if os.getenv("TK_Q4_ROUTE"):
    class Hook:
        @staticmethod
        def find_spec(fullname, path=None, target=None):
            if fullname not in ("sglang.srt.layers.attention.qsa.config",
                                "sglang.srt.models.qwen4_exp"):
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            load = spec.loader.exec_module

            def apply(module):
                load(module)
                from bench.qwen4.routes import install
                install(module, os.environ["TK_Q4_ROUTE"])

            spec.loader.exec_module = apply
            return spec

    sys.meta_path.insert(0, Hook)
