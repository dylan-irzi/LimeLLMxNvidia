"""Compila kernels.cu a pascal.ptx y qwen4.cu a qwen4.ptx.

CUDA 13 ya no genera código para Pascal, pero su PTX para compute_75 solo usa instrucciones que
sm_61 también tiene. Se cambia el objetivo declarado y el ensamblador del driver, que comprueba cada
instrucción contra sm_61, hace el resto. Con CUDA 12 se compila directamente para compute_61.
"""
import os, pathlib, re, shutil, subprocess, sys

here = pathlib.Path(__file__).resolve().parent
nvcc = shutil.which("nvcc") or sys.exit("Falta nvcc en el PATH")
archs = subprocess.run([nvcc, "--list-gpu-arch"], capture_output=True, text=True).stdout
arch = "compute_61" if "compute_61" in archs else "compute_75"
cmd = [nvcc, "-ptx", f"-arch={arch}", "-O3", "-std=c++17", "-ftz=true", "-prec-div=false", "-prec-sqrt=false", "-Wno-deprecated-gpu-targets"]
if os.name == "nt":
    found = sorted(pathlib.Path(r"C:\Program Files\Microsoft Visual Studio").glob("*/*/VC/Tools/MSVC/*/bin/Hostx64/x64"))
    if found: cmd += ["-ccbin", str(found[-1])]
args = sys.argv[1:]          # para experimentos: origen.cu salida.ptx -DOPCION=...
jobs = [(pathlib.Path(args[0]), pathlib.Path(args[1]))] if args else [(here / "kernels.cu", here / "pascal.ptx"), (here / "qwen4.cu", here / "qwen4.ptx")]
for source, out in jobs:
    subprocess.run(cmd + args[2:] + ["-o", str(out), str(source)], check=True)
    text = out.read_text()
    text = re.sub(r"^\.version .*$", ".version 6.4", text, flags=re.M)
    text = re.sub(r"^\.target .*$", ".target sm_61", text, flags=re.M)
    # Solo es una pista para el optimizador y el PTX 6.4 no la conoce.
    text = re.sub(r'^\s*\.pragma "used_bytes_mask.*$\n', "", text, flags=re.M)
    out.write_text(text, newline="\n")
    print(out, len(text) // 1024, "KiB desde", arch)
