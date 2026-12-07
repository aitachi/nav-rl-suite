#!/bin/bash
# README 运行展示素材捕获 v2:轻依赖先行,重依赖后台
cd /home/aitachi/nav-rl-suite-run 2>/dev/null || { cp -r /mnt/c/Users/ASUS/Desktop/ros/nav-rl-suite /home/aitachi/nav-rl-suite-run && cd /home/aitachi/nav-rl-suite-run; }
PYU=https://mirrors.aliyun.com/pypi/simple/
mkdir -p /tmp/readme_demos

# 轻依赖:dem o1/2(planner tests + inspection demo)
.venv_readme/bin/pip install --no-cache-dir -i $PYU -q numpy opencv-python-headless pytest 2>&1 | tail -1
echo "=== DEMO 1: planner tests ==="
.venv_readme/bin/python -m pytest tests/test_planners.py tests/test_hierarchical.py -q > /tmp/readme_demos/planner_tests.txt 2>&1
tail -2 /tmp/readme_demos/planner_tests.txt
echo "=== DEMO 2: inspection demo ==="
timeout 300 .venv_readme/bin/python -m nav_rl.inspection.demo > /tmp/readme_demos/inspection_demo.txt 2>&1
tail -6 /tmp/readme_demos/inspection_demo.txt
echo LIGHT_DONE

# 重依赖:demo 3/4(nav evaluate + loco diagnose)
.venv_readme/bin/pip install --no-cache-dir -i $PYU -q torch stable-baselines3 gymnasium mujoco 2>&1 | tail -1
echo "=== DEMO 3: nav evaluate ==="
timeout 900 .venv_readme/bin/python -m nav_rl.evaluate --run runs/sac_diff --episodes 10 > /tmp/readme_demos/nav_eval.txt 2>&1
tail -2 /tmp/readme_demos/nav_eval.txt
echo "=== DEMO 4: locomotion diagnose ==="
timeout 900 .venv_readme/bin/python -m nav_rl.locomotion.diagnose --run runs/sac_quad_vel --episodes 3 > /tmp/readme_demos/loco_diag.txt 2>&1
tail -14 /tmp/readme_demos/loco_diag.txt
echo ALL_DEMOS_DONE
