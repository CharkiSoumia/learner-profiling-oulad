"""Run first:  python check_env.py /path/to/oulad   -> verifies packages and the 7 OULAD files."""
import importlib, os, sys
ok = True
for m in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "matplotlib"]:
    try:
        importlib.import_module(m); print("OK      ", m)
    except Exception as e:
        ok = False; print("MISSING ", m, "-> pip install", "scikit-learn" if m == "sklearn" else m)
try:
    importlib.import_module("hmmlearn"); print("OK       hmmlearn")
except Exception:
    print("optional hmmlearn missing (only the HMM comparator of E5 will be skipped): pip install hmmlearn")
if len(sys.argv) > 1:
    need = ["courses", "assessments", "vle", "studentInfo", "studentRegistration", "studentAssessment", "studentVle"]
    for n in need:
        p = os.path.join(sys.argv[1], n + ".csv")
        if os.path.exists(p):
            print("OK      ", n + ".csv", f"{os.path.getsize(p)/1e6:.1f} MB")
        else:
            ok = False; print("MISSING ", p)
print("\nALL GOOD" if ok else "\nFIX THE ITEMS ABOVE FIRST")
