import pathlib, sys, triton
p = pathlib.Path(triton.__file__).parent / "language/extra/cuda/utils.py"
s = p.read_text()
old1 = "    assert arg.type.scalar.is_fp16() or arg.type.scalar.is_fp32()\n    downcast_val = arg\n"
new1 = ("    downcast_val = arg\n"
        "    # Only fp16 converts to fp8e4b15 directly: other sources go through fp32, as in the interpreter.\n"
        "    if not (arg.type.scalar.is_fp16() or arg.type.scalar.is_fp32()):\n"
        "        downcast_val = downcast_val.to(core.float32, _semantic=_semantic)\n")
old2 = "    if arg.type.scalar.is_fp32():\n        downcast_val = downcast_val.to(core.float16"
new2 = "    if downcast_val.type.scalar.is_fp32():\n        downcast_val = downcast_val.to(core.float16"
assert s.count(old1) == 1 and s.count(old2) == 1, "release file differs from main here"
p.write_text(s.replace(old1, new1).replace(old2, new2))
print("patched", p)
