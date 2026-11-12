# Improve @data_generation/render_demos.py
* Only render successful demos evaluated by @data_generation/render_demos.py.
* Create a config file called "render_demos.yaml" and put it in @data_generation/configs. Argument should only be the path to the config file, and a default value should be set. 
* Head, left, and right camera config should be set in the config file. The camera config should be the same used in data generation of @examples/8_replay_to_lerobot.py.
* Can choose from four different actions.
  - joint absolute  
  - joint delta     
  - ee absolute pose 
  - ee delta pose
* The state should be either current ee pose (if use ee action) or current joint angles (if use joint action).
* EE pose representation should be the same as @examples/8_replay_to_lerobot.py (rotation vector for orientation).

