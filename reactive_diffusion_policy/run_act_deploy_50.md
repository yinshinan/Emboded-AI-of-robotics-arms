# ACT Deploy Command

Use this exact single-line command. Do not insert line breaks inside `PYTHONPATH`, `--checkpoint`, or the `FRANKA_*` assignments.

```bash
cd /home/yanrihong/yuhan_ws/src/reactive_diffusion_policy && source .venv/bin/activate && source /opt/ros/humble/setup.bash && export PYTHONPATH="/home/yanrihong/yuhan_ws/src:/home/yanrihong/yuhan_ws/src/reactive_diffusion_policy:$PYTHONPATH" && FRANKA_SERVER_URL="http://192.168.1.144:29000/ctl" FRANKA_ZMQ_SERVER_URL="tcp://192.168.1.144:29010" .venv/bin/python deploy_franka_vita_rdp.py --checkpoint "/mnt/WD/yuhan_rdp/outputs/2026.06.26/act_button_velocity_active_train_60/checkpoints/latest.ckpt" --device cuda:0 --enable-arm --enable-gripper --num-inference-steps 8
```

Duration controls:

- `--duration-ms` sets the duration of each velocity command sent to the robot.
- `--max-duration-s` sets the total rollout time.
- The control machine can also cap command duration with `FRANKA_MAX_VELOCITY_COMMAND_DURATION_MS`.

Example with explicit duration:

```bash
cd /home/yanrihong/yuhan_ws/src/reactive_diffusion_policy && source .venv/bin/activate && source /opt/ros/humble/setup.bash && export PYTHONPATH="/home/yanrihong/yuhan_ws/src:/home/yanrihong/yuhan_ws/src/reactive_diffusion_policy:$PYTHONPATH" && FRANKA_SERVER_URL="http://192.168.1.144:29000/ctl" FRANKA_ZMQ_SERVER_URL="tcp://192.168.1.144:29010" .venv/bin/python deploy_franka_vita_rdp.py --checkpoint "/mnt/WD/yuhan_rdp/outputs/2026.06.26/act_button_velocity_active_train_60/checkpoints/latest.ckpt" --device cuda:0 --enable-arm --enable-gripper --num-inference-steps 8 --duration-ms 500 --max-duration-s 10
```

If you want a detached run:

```bash
tmux new-session -d -s act_deploy_50 "cd /home/yanrihong/yuhan_ws/src/reactive_diffusion_policy && source .venv/bin/activate && source /opt/ros/humble/setup.bash && export PYTHONPATH=/home/yanrihong/yuhan_ws/src:/home/yanrihong/yuhan_ws/src/reactive_diffusion_policy:\$PYTHONPATH && FRANKA_SERVER_URL=http://192.168.1.144:29000/ctl FRANKA_ZMQ_SERVER_URL=tcp://192.168.1.144:29010 .venv/bin/python deploy_franka_vita_rdp.py --checkpoint /mnt/WD/yuhan_rdp/outputs/2026.06.26/act_button_velocity_active_train_60/checkpoints/latest.ckpt --device cuda:0 --enable-arm --enable-gripper --num-inference-steps 8"
```
