import pytest
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def fp8e4b15_cast_kernel(X, Y, B: tl.constexpr):
    offs = tl.arange(0, B)
    x = tl.load(X + offs)
    tl.store(Y + offs, x.to(tl.float8e4b15).to(tl.float32))


@pytest.mark.parametrize("arch", [70, 80])
@pytest.mark.parametrize("src_ty", ["fp16", "fp32", "bf16", "fp64", "fp8e5", "i8", "i16", "i32", "i64", "u8", "u32"])
def test_fp8e4b15_cast_from_any_type(arch, src_ty):
    src = ASTSource(fp8e4b15_cast_kernel, {"X": f"*{src_ty}", "Y": "*fp32", "B": "constexpr"}, constexprs={"B": 16})
    triton.compile(src, target=GPUTarget("cuda", arch, 32), options={"num_warps": 1})


@triton.jit
def arange_kernel(Y, B: tl.constexpr):
    offs = tl.arange(0, B)
    tl.store(Y + offs, offs.to(tl.float8e4b15).to(tl.float32))


def test_fp8e4b15_cast_from_arange():
    src = ASTSource(arange_kernel, {"Y": "*fp32", "B": "constexpr"}, constexprs={"B": 16})
    triton.compile(src, target=GPUTarget("cuda", 80, 32), options={"num_warps": 1})
