"""Blender MCP 애드온(localhost:9876) 클라이언트.
사용: python mcp.py code file.py | python mcp.py <command> '<json params>'"""
import socket, json, os, sys
def call(cmd, params=None, timeout=900):
    s = socket.create_connection(("localhost", 9876)); s.settimeout(timeout)
    s.sendall(json.dumps({"type": cmd, "params": params or {}}).encode())
    buf = b""
    while True:
        d = s.recv(65536)
        if not d: raise RuntimeError("closed: " + buf[:300].decode(errors="replace"))
        buf += d
        try: r = json.loads(buf); break
        except ValueError: pass
    s.close(); return r
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "code":
        r = call("execute_code", {"code": f"__file__ = {os.path.abspath(sys.argv[2])!r}\n" + open(sys.argv[2], encoding="utf-8").read()})
        if r.get("status") == "success": print(r["result"]["result"])
        else:
            m = r.get("message", str(r))
            print("ERROR", m.replace("\\n", "\n")); sys.exit(1)
    else:
        print(json.dumps(call(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}), ensure_ascii=False, indent=1)[:12000])
