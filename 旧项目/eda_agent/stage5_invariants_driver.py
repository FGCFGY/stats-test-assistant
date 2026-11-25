# -*- coding: utf-8 -*-
"""阶段 5 · 不变量测试的批量子进程入口（可信代码，非模型生成）。

在一个子进程里依次执行同一份 agent2 脚本的多个用例，避免每个用例都重新
启动解释器、重复 import numpy/pandas/scipy。隔离边界仍由 stage5_sandbox
负责：清空密钥环境变量、临时工作目录、整批超时。

每个用例使用独立的命名空间 exec 脚本源码，脚本之间的全局变量不会互相污染；
脚本通过 STAGE5_INPUT 读取输入、写自己的输出文件。
"""

from __future__ import annotations

import json
import os
import sys
import traceback


def main() -> int:
    raw = os.environ.get("STAGE5_BATCH_INPUT")
    if not raw:
        sys.stderr.write("STAGE5_BATCH_INPUT missing\n")
        return 2

    try:
        payload = json.loads(raw)
        script_path = str(payload["script_path"])
        cases = payload["cases"]
        marks_path = str(payload["marks_path"])
        with open(script_path, encoding="utf-8") as handle:
            source = handle.read()
        code = compile(source, script_path, "exec")
    except Exception as exc:
        sys.stderr.write("batch setup failed: %s\n" % exc)
        return 2

    marks = []
    for case in cases:
        os.environ["STAGE5_INPUT"] = json.dumps(case["input"], ensure_ascii=False)
        mark = {"id": case["id"], "status": "ok", "detail": ""}
        namespace = {"__name__": "__main__", "__file__": script_path}
        try:
            exec(code, namespace)
        except SystemExit as exc:
            code_value = exc.code
            mark["status"] = "ok" if code_value in (0, None) else "exit"
            mark["detail"] = "SystemExit:%s" % (code_value,)
        except Exception as exc:
            mark["status"] = "exception"
            mark["detail"] = "%s: %s" % (type(exc).__name__, exc)
            traceback.print_exc(file=sys.stderr)
        marks.append(mark)

    try:
        with open(marks_path, "w", encoding="utf-8") as handle:
            json.dump({"cases": marks}, handle, ensure_ascii=False)
    except Exception as exc:
        sys.stderr.write("write marks failed: %s\n" % exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
