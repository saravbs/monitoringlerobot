import os
import torch
import av
import mujoco
import lerobot

print("===== Environment Test =====")
print("Python:", __import__("sys").version)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    print(f"GPU {i}:", torch.cuda.get_device_name(i))

print("AV:", av.__version__)
print("MuJoCo:", mujoco.__version__)
print("LeRobot:", lerobot.__file__)

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
print("SmolVLA import: OK")

os.environ["MUJOCO_GL"] = "egl"
print("MUJOCO_GL:", os.environ["MUJOCO_GL"])

print("============================")
