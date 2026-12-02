"""Build the E228 guard-only derivative from the exact E218 loader-repair source."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

HERE=Path(__file__).resolve().parent


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def fp(p):
    return sha256(p.read_bytes()).hexdigest()


def load():
    p=HERE/"DEVICE_LOCK_E228.json"
    data=json.loads(p.read_bytes())
    check(data["study"]=="E228" and data["expected_device_name"]=="NVIDIA L4"
          and data["expected_compute_capability"]==[8,9] and data["cuda_arch"]=="sm_89"
          and data["expected_runtime"]==12080 and data["expected_cublaslt"]==120804
          and data["n"]==1024 and not data["external_native_or_model_inputs"],"wrong frozen L4 identity")
    check(fp(HERE/"e218-rtx-reference.json")==data["ancestor_rtx_summary_sha256"],"original RTX summary changed")
    return data


def verify_source(ancestor,lock):
    p=ancestor/"E218_STAGE.sha256"
    check(fp(p)==lock["ancestor_loader_manifest_sha256"], "E218 loader-repair manifest changed")
    files={}
    for s in p.read_text().splitlines():
        pin,name=s.split("  ",1)
        f=ancestor/name
        check(name==Path(name).name and name not in files and f.is_file() and not f.is_symlink()
              and fp(f)==pin, "inherited loader-repair source bytes changed")
        files[name]=pin
    check(len(files)==11 and {p.name for p in ancestor.iterdir()}==set(files)|{"E218_STAGE.sha256"},
          "ancestor source-only closure differs")
    return files


def replace_one(s,old,new):
    check(s.count(old)==1 and old!=new,"guard-only amendment no longer matches one exact ancestor expression")
    return s.replace(old,new)


CXX_OLD='''    require(runtime == 12080 && std::string(prop.name).find("RTX PRO 6000") != std::string::npos,
            "wrong runtime or target GPU device");'''
CXX_L4='''    require(runtime == 12080 && cublasLtGetCudartVersion() == 12080 && cublasLtGetVersion() == 120804
            && prop.major == 8 && prop.minor == 9 && std::string(prop.name) == "NVIDIA L4",
            "E228 requires live NVIDIA L4 capability 8.9 and the frozen CUDA/cuBLASLt runtime");'''
VERIFY_OLD='''          and h["seeds"] == list(SEEDS) and h["only_generated_data"] and "RTX PRO 6000" in h["device"]
          and h["cuda_runtime"] == h["cublaslt_cudart"] == 12080'''
VERIFY_L4='''          and h["seeds"] == list(SEEDS) and h["only_generated_data"] and h["device"] == "NVIDIA L4"
          and h["compute_capability"] == [8, 9] and h["cublaslt_version"] == 120804
          and h["cuda_runtime"] == h["cublaslt_cudart"] == 12080'''
FIXTURE_OLD='''"only_generated_data":True,"device":"NVIDIA RTX PRO 6000","cuda_runtime":12080,"cublaslt_cudart":12080,'''
FIXTURE_L4='''"only_generated_data":True,"device":"NVIDIA L4","compute_capability":[8,9],"cublaslt_version":120804,"cuda_runtime":12080,"cublaslt_cudart":12080,'''
CHANGES={"projection_search.cu":(CXX_OLD,CXX_L4),
         "verify_receipt.py":(VERIFY_OLD,VERIFY_L4),
         "fixture_receipt.py":(FIXTURE_OLD,FIXTURE_L4)}


def prepare(ancestor,out):
    lock=load()
    metadata=verify_source(ancestor,lock)
    out.mkdir(mode=0o700)
    patched={}
    same={}
    for file,(old,new) in CHANGES.items():
        original=(ancestor/file).read_text()
        result=replace_one(original,old,new)
        check(replace_one(result,new,old)==original,"computed addition touched benchmark calculation")
        (out/file).write_text(result)
        patched[file]={"original":metadata[file],"live_l4_guard_only":fp(out/file)}
    for file in ("fixture.hpp","host_fixture.cpp","HOST_FIXTURE_FNV64.txt"):
        copyfile(ancestor/file,out/file)
        check(fp(out/file)==metadata[file],"exact host fixture differs")
        same[file]=metadata[file]
    info={"study":"E228","guard_only_derivative":True,"original_calculation_and_host_fixture_exact":True,
          "compute_arch":lock["cuda_arch"],"expected_compute_capability":lock["expected_compute_capability"],
          "ancestor_e218_loader_manifest_sha256":lock["ancestor_loader_manifest_sha256"],
          "device_identity_changes":patched,"unchanged_host_fixtures":same}
    (out/"derivative-receipt.json").write_text(json.dumps(info,sort_keys=True,indent=2)+"\n")
    print("E228 guard-only derivative",fp(out/"derivative-receipt.json"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--ancestor",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    import os
    os.umask(0o077)
    prepare(a.ancestor,a.output)
