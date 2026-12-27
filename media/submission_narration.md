# Narration script for `submission.mp4`

The on-screen text of the video, section by section. It can be read as a voice-over.

**SO-101 Paddle Ball Balance** (15.7 s)

An SO-101 arm with a table-tennis paddle keeps a ping-pong ball on it. Built on Cyberwave. Trained with PPO in local MuJoCo. Run in the Cyberwave cloud simulation through the SDK. Cyberwave Builders Program, Cohort 3, Simulation Track

**The problem** (16.4 s)

A ball on a flat paddle does not stay there. Any small tilt makes it roll off. Keeping it on needs a controller that reacts to the ball all the time. Can a policy trained on a local PC do that for a robot twin that runs in Cyberwave's cloud simulation?

**Step 1. Two assets made on Cyberwave**

Left: an SO-101 arm with a table-tennis paddle fixed in its gripper. Right: a table-tennis ball. Both images are Cyberwave's own previews of the assets.

**Step 2. A Cyberwave environment with two digital twins**

The environment "Ping Pong Balance on SO101" places the ball on the paddle. An RL task, "SO101 Paddle Ball Balance", is defined on this environment.

**Step 3. Cyberwave simulation with no controller**

The arm holds its pose, but the paddle is not perfectly level. The ball rolls off within a few seconds. (The camera is being zoomed during this clip.)

**Step 4. The plan**

Export the scene from Cyberwave, train a policy locally, push the task back to Cyberwave, then drive the arm twin in the Cyberwave cloud simulation with the trained policy.

**Step 5. Training with PPO in local MuJoCo**

The same episode at six stages of training. Early policies drop the ball; later ones keep it on. The curve is the success rate on held-out episodes.

**Step 6. The trained policy in local MuJoCo**

The ball is shoved at 0.10 to 0.20 m/s and the policy brings it back to the centre. Locally the policy sees the ball with no delay. In the cloud simulation it does not.

**Step 7. The link to the cloud simulation is slow** (24.5 s)

A joint command takes 0.2 to 0.55 s to act in the Cyberwave simulation. The state that comes back is about 0.5 s old, and commands arrive in bursts. So the policy acts on a local copy of the scene that runs ahead by that delay. The same joint targets go to the Cyberwave arm through the SDK. Cyberwave's joint and ball measurements keep correcting the local copy.

**Step 8. The policy balances the ball in the Cyberwave cloud simulation**

Cyberwave environment page, Simulate mode, real time. The arm is driven from a local PC through the SDK. The ball stays on the paddle for the full 60 s run. The first 27 s are shown.

**Results** (16.8 s)

Local MuJoCo: 100% of 100 held-out episodes. Cyberwave cloud simulation: ball held for 60 s and 61 s in two runs. Task code, training adapter and checkpoints are uploaded to the Cyberwave RL task. Code and README: github.com/PrinceP/so101-paddle-ball-balance
