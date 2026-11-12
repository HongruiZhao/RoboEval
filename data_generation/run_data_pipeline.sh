# Build the RoboEval LeRobot dataset: evaluate demos -> render successful ones -> convert to LeRobot v3.0.

set -euo pipefail # stop ath the first fail

source "$(conda info --base)/etc/profile.d/conda.sh"
CONFIGS=data_generation/configs

conda activate roboeval
python data_generation/eval_demos.py --config "$CONFIGS/eval_demos.yaml"
python data_generation/render_demos.py --config "$CONFIGS/render_demos.yaml"

conda activate molmoact2   # lerobot lives here, not in the roboeval env
python data_generation/convert_to_lerobot.py --config "$CONFIGS/convert_to_lerobot.yaml"
