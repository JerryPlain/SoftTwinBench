"""Closed-loop control benchmark on the soft gripper.

``base``       plant / controller interfaces, the twin self-plant
``tasks``      the four reference tasks
``evaluate``   the closed-loop runner (one timing convention)
``metrics``    rollout scores
``pid``        PID and gain-scheduled (piecewise-constant / fuzzy) PID
``tracking``   twin-based tracking problem and Kalman observer shared by MPC and MPPI
``mpc``        linear MPC (nominal / offset-free) with a twin predictor
``mppi``       sampling-based MPPI with a twin predictor
``tuning``     plant-side tuning helpers (DC gain, step cost, coordinate descent)
``build``      benchmark configuration: plants and controllers by name
"""
