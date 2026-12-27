"""Record the software/hardware environment to logs/environment.json."""
import json, os, platform, shutil, subprocess, sys
import numpy, scipy, torch, matplotlib, yaml, pandas
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return str(e)
env = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
       "cpu": sh("sysctl -n machdep.cpu.brand_string") or platform.processor(),
       "numpy": numpy.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
       "torch_cuda": torch.cuda.is_available(), "torch_mps": torch.backends.mps.is_available(),
       "matplotlib": matplotlib.__version__, "pyyaml": yaml.__version__, "pandas": pandas.__version__,
       "matlab_app": [p for p in os.listdir("/Applications") if p.startswith("MATLAB")] if os.path.isdir("/Applications") else [],
       "ros2_on_path": shutil.which("ros2"), "gz_on_path": shutil.which("gz"), "docker_on_path": shutil.which("docker")}
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
json.dump(env, open(os.path.join(ROOT, "logs", "environment.json"), "w"), indent=2)
print(json.dumps(env, indent=2))
