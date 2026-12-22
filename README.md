# walkbook

Teach a legged robot to walk on a MacBook. No GPU, no cloud.

You give it a robot file (MJCF). It finds the legs, the feet and a standing pose, runs four thousand
copies of the robot in plain MuJoCo on your CPU cores, and trains a walking policy with PPO.
On my M4 Pro the example humanoid is on its feet after five minutes and walking after ten. The
full run takes 42.

![the exported page](docs/page.jpg)

Everything here is simulation. Nothing in this repo has been tried on a real robot.

## Try it

```
git clone https://github.com/nothingcanstopp/walkbook
cd walkbook
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Python 3.11 or newer, I use 3.12. It needs mujoco, numpy and torch.

A trained walk comes with the repo, so you can look before you train:

```
walkbook play robots/imago
walkbook export robots/imago
```

`play` walks the robot for 20 seconds and prints what it measured:

```
imago: 20 s, asked for 0.51 m/s
  went     9.93 m forward, 0.50 m/s
  drift    0.48 m off the line, turned 3.7 deg
  falls    0
  tilt     7.0 deg at most
  height   0.82 m
  steps    49, 0.41 m a stride
```

`export` writes one html file. Open it and the robot walks in your browser, with the same physics
and the same policy. You can steer it and shove it. Send the file to anyone. It loads MuJoCo and
three.js from a CDN, so it needs a connection.

Then train it yourself:

```
walkbook train robots/imago/imago.xml
```

It takes the performance cores and leaves the rest of the machine to you. The run goes to
`runs/imago` and is saved every 50 updates. `--resume` carries on from the last save.

## Your own robot

```
walkbook look myrobot.xml
```

This prints what walkbook understood, before you spend an hour on it. For the Unitree G1 from
MuJoCo Menagerie, with no help from me, it says:

```
g1: 33.3 kg, base 0.75 m off the floor, 29 motors on 29 joints
feet    left_ankle_roll_link, right_ankle_roll_link
leg     left_ankle_roll_link: left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint,
        left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint
leg     right_ankle_roll_link: right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint,
        right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint
held    waist_yaw_joint, waist_roll_joint, waist_pitch_joint, left_shoulder_pitch_joint,
        left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_roll_joint,
        left_wrist_pitch_joint, left_wrist_yaw_joint, right_shoulder_pitch_joint,
        right_shoulder_roll_joint, right_shoulder_yaw_joint, right_elbow_joint,
        right_wrist_roll_joint, right_wrist_pitch_joint, right_wrist_yaw_joint
walk    0.49 m/s, 1.30 strides a second, feet lift 6 cm

joint                         stance      kp     kd  peak N m  reach
left_hip_pitch_joint           -0.28    88.0   2.93      88.0   0.60
left_hip_roll_joint             0.00   139.0   4.63     139.0   0.30
left_hip_yaw_joint              0.00    88.0   2.93      88.0   0.30
left_knee_joint                 0.59   139.0   4.63     139.0   0.60
left_ankle_pitch_joint         -0.31    50.0   1.67      50.0   0.35
left_ankle_roll_joint           0.00    50.0   1.67      50.0   0.20
right_hip_pitch_joint          -0.28    88.0   2.93      88.0   0.60
right_hip_roll_joint            0.00   139.0   4.63     139.0   0.30
right_hip_yaw_joint             0.00    88.0   2.93      88.0   0.30
right_knee_joint                0.59   139.0   4.63     139.0   0.60
right_ankle_pitch_joint        -0.31    50.0   1.67      50.0   0.35
right_ankle_roll_joint          0.00    50.0   1.67      50.0   0.20

note    the model steps every 2 ms; training steps every 5 ms
note    no floor: one was added
note    the servo gains in the model are stiff for its motors (left_ankle_pitch_joint: kp 500
        against 50 N m of torque): on 12 of the joints the policy drives, training uses kp = peak
        torque. Write kp in the .toml to keep yours
note    17 joints keep the servo gains written in the model
note    the legs are straight in keyframe stand: the knees were bent to bring the hips 2.8 cm down
```

What it works out by itself:

- **Feet.** It stands the robot in the pose the model gives (a keyframe called `home` or `stand` if
  there is one) and sees which bodies touch the floor.
- **Legs.** The driven joints between each foot and the base. Arms, head and the rest are held still.
- **Gait.** Left and right take turns. With four feet, the diagonal pairs.
- **Servos.** Every driven joint becomes a position servo with a torque limit. If the model has no
  gains, or gains far from what the motor can give, kp is set to the peak torque and kd to kp/30.
  Far means so stiff that the motor saturates a few degrees off target, or so soft that it cannot
  hold a pose.
- **Stance.** Legs drawn straight get their knees bent a little, if a joint stop says which way the
  knee bends. A robot cannot learn from locked knees.
- **Task.** Walking speed, stride rate and foot lift are scaled from the height of the hips.

What it cannot know:

- Which way is forward. It assumes +x.
- The rated torque and no-load speed of your motors. Without them the motor report gives N m and
  rad/s but no percentages.

If it cannot train the robot it stops and says why, for example that no body touches the floor.

When it guesses wrong, put a `myrobot.toml` next to the xml. Every line is optional:

```toml
feet = ["left_foot", "right_foot"]
keyframe = "stand"
drive = ["waist_yaw"]        # also give these joints to the policy
hold = ["left_toe"]          # keep these still

[stance]
left_knee = 0.5

[joint."*_knee"]             # patterns work
peak = 240                   # N m
rated = 60                   # N m
speed = 25.1                 # rad/s with no load
kp = 200
kd = 6
scale = 0.7                  # rad for one unit of policy output

[task]
speed = 0.5                  # m/s
stride_hz = 1.25
clearance = 0.07             # m

[reward]
lift = 1.0
```

`robots/imago/imago.toml` is a real one.

## What you will see

A line every ten updates:

```
    1  reward  -0.02/s  falls   0.0%/s  speed error  90%  feet in time  78%  noise 0.50  46k steps/s  0 min
   10  reward  -1.38/s  falls  84.4%/s  speed error 101%  feet in time  75%  noise 0.46  54k steps/s  0 min
   30  reward   0.26/s  falls  69.3%/s  speed error  54%  feet in time  78%  noise 0.39  56k steps/s  1 min
   60  reward   1.55/s  falls   7.6%/s  speed error  50%  feet in time  81%  noise 0.34  50k steps/s  2 min
```

*falls* is how many of the robots fall each second. *speed error* is how far they are from the speed
they were asked for. *feet in time* is how often each foot is on or off the ground when the stride
clock says so. *noise* is how much the policy is still trying things at random.

This is Imago on the M4 Pro:

| minute | update | falls a second | speed error | feet in time | |
|---|---|---|---|---|---|
| 0.5 | 16 | 80 % | 88 % | 76 % | every robot falls, again and again |
| 1 | 33 | 66 % | 52 % | 78 % | most still fall |
| 2 | 66 | 5.7 % | 51 % | 79 % | they stay up and creep at half the speed, feet on the floor |
| 5 | 169 | 0.5 % | 23 % | 87 % | steps. The feet come off the floor |
| 10 | 345 | 0.1 % | 12 % | 97 % | a walk at the speed that was asked |
| 20 | 702 | 0.1 % | 10 % | 98 % | the same walk, holding its line better |
| 42 | 1500 | 0.0 % | 9 % | 98 % | done |

I stopped one run at update 200, six minutes in. `walkbook play` measured 9.2 m in 20 seconds
without a fall, but the robot had turned 42 degrees off its line. At the end of the full run it
is 9.9 m and 3.7 degrees.

If your curve looks like this but slower, leave it alone. If it is stuck, see below.

To watch instead of read, add `--watch`:

```
walkbook train robots/imago/imago.xml --watch
```

It prints an address. Open it and you get five robots walking on whatever the run has learned so
far, with the curves next to them. They get the newest policy every five updates. They are fresh
robots in your browser, not the ones being trained. Watching cost nothing I could measure: 150
updates ran at 55.7 k steps a second with the page open and drawing, and at 55.7 k without it.

![five robots and the curves, nine minutes into a run](docs/watch.jpg)

## The reward, one line each

Per second, set in `walkbook/env.py`. Change any of them under `[reward]` in the toml.

| term | weight | what it is for |
|---|---|---|
| track_lin | 1.2 | go at the speed that was asked, forward and sideways |
| track_ang | 0.8 | turn at the rate that was asked |
| lag | -2.0 | every bit of missing speed costs. Without it, standing still is a comfortable answer |
| alive | 0.3 | a little for every second on its feet |
| step | 0.5 | each foot down when the stride clock says down, up when it says up |
| lift | 0.5 | the foot in the air reaches the asked height |
| lin_z | -1.0 | bouncing up and down |
| ang_xy | -0.05 | rocking |
| tilt | -2.0 | leaning |
| height | -7.0 | hips lower or higher than in the stance |
| torque | -0.2 | torque as a share of each motor's peak, squared |
| rate | -0.03 | changing its mind from one step to the next |
| acc | -2.5e-7 | joint acceleration |
| vel | -5e-4 | joint speed |
| limit | -5.0 | joints close to their end stops |
| hips | -0.6 | the joints that swing a leg sideways or twist it, away from the stance |
| swing | -0.1 | dragging the foot low while it is in the air |
| slip | -1.0 | a foot sliding while it is on the floor |
| narrow | -1.0 | feet closer together than in the stance. Stops crossed legs |
| still | -0.3 | moving when asked to stand |
| fall | -1 | once, and the episode ends |

One thing is not learned. While the robot is asked to move, the stride clock itself bends each leg
in turn, just enough to bring the sole off the floor. The policy adds its own motion on top. I added
this after watching two runs find other answers: one stood still for the whole run and one slid
its feet along the floor without ever lifting them.

## When it does not walk

- **Falls stay high after update 150.** The servos are probably too stiff or the stance is bad. Look
  at the notes `walkbook look` prints. Lower `kp`, or lower `scale` on the joints that shake.
- **It stands and never moves.** Speed error sits near 90 % and falls are near zero. Raise `lag`.
- **It moves but shuffles.** Speed is fine, feet in time stays under 80 %. Raise `clearance` in
  `[task]`, or `lift` in `[reward]`.
- **It walks but turns off its line.** Train longer. Turning is the last thing it learns. If it never
  comes, raise `track_ang`.
- **`walkbook play` shows a motor at 100 % of peak.** The motor is too small for this walk, or the
  walk is too fast for the robot. Lower `speed` in `[task]` and look again.
- **Steps per second is much lower than in the table.** Something else is using the cores, or the
  robot is a bigger job. More joints and more collision shapes cost time: the G1 with 29 joints
  runs at about 40 k steps a second here, Imago with 14 at 59 k.

## Is my motor enough

`walkbook play` ends with a table like this:

```
  joint                       peak torque  of peak       rms  of rated  peak speed  of no-load
  left_hip_pitch                 49.2 N m     41 %  19.7 N m      49 %   3.6 rad/s        17 %
  left_hip_roll                  31.7 N m     26 %  15.5 N m      39 %   1.5 rad/s         7 %
  left_hip_yaw                   14.5 N m     24 %   5.2 N m      26 %   0.7 rad/s         3 %
  left_knee                      78.2 N m     33 %  30.2 N m      50 %   9.7 rad/s        39 %
  left_ankle_pitch               49.5 N m     26 %  22.3 N m      35 %   5.1 rad/s        20 %
  left_ankle_roll                15.9 N m     13 %   5.8 N m      14 %   2.1 rad/s         5 %
  right_hip_pitch                37.2 N m     31 %  19.6 N m      49 %   2.8 rad/s        13 %
  right_hip_roll                 28.6 N m     24 %  15.1 N m      38 %   1.4 rad/s         7 %
  right_hip_yaw                  16.7 N m     28 %   5.0 N m      25 %   0.7 rad/s         3 %
  right_knee                     88.8 N m     37 %  28.4 N m      47 %   8.5 rad/s        34 %
  right_ankle_pitch              54.5 N m     28 %  23.3 N m      36 %   5.0 rad/s        19 %
  right_ankle_roll               15.4 N m     13 %   5.6 N m      14 %   2.0 rad/s         5 %
  waist_yaw                       5.7 N m     16 %   2.7 N m      25 %   0.5 rad/s         1 %
  torso                          39.4 N m     23 %  13.1 N m      22 %   1.1 rad/s        13 %

  no motor reached its torque limit. Closest: left_hip_pitch at 41 %
```

*of peak* is the most torque the walk asked from that joint, as a share of what the motor can give.
*of rated* is the same for the torque it holds on average, which is what heats the motor. *of
no-load* is the fastest it had to turn. If you are choosing motors for a robot that does not exist
yet, this is the table to look at: write the motor you are thinking of into the toml, train, and see
how much of it the walk uses.

`--speed 0.3 0.8` walks it at several speeds. The shipped policy does both without a fall. At
0.8 m/s the left hip pitch motor is the closest to its limit, at 66 %. `--json report.json` saves
the numbers.

## Copying a motion

The second mode trains the robot to follow a recording instead of a speed command:

```
walkbook mimic mujoco_menagerie/unitree_g1/g1.xml walk1_subject1.csv --start 10 --end 40
```

The recording is a csv with one row per frame: base position, base quaternion (x y z w) and one
angle for every driven joint, in the model's order. That is the format of the
[LAFAN1 retargeting dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
for the G1, at 30 frames a second. Download the clips yourself. They are CC BY-NC-ND, so they are
not in this repo, and neither is any policy trained on them.

Here the policy drives every joint, arms too. It sees the next frames of the recording and how far
it is off, and answers with corrections on top of the recording's own joint angles. `play`,
`export` and `--watch` work as they do for a walk. `play` reports how often the robot lost the
recording and how far off it was.

What I measured, on the 30 seconds of walking in the command above: with no policy at all the robot
is off the recording in under a second. After 300 updates, 17 minutes, it follows all 30 seconds
without losing them, 4.3 degrees off in the joints and 5 cm at the hands and feet. The full 1500
updates took 79 minutes at 32 k steps a second. At the end it is 2.4 degrees and 2.5 cm off, and
the base stays within 9 cm of where the recording has it.

A dance is harder. I gave 30 seconds of one (`dance1_subject1.csv --start 10 --end 40`) the same
1500 updates, 82 minutes. After 600 of them the robot lost the recording five times in the 30
seconds. At the end it lost it once, in the first second, and was 4.5 degrees and 5.5 cm off. I
have not tried a jump.

Comparing hands and feet around the robot's own base, not in the room, is from BeyondMimic. I read
it in [m1mic-mlx](https://github.com/VittorioPastore/m1mic-mlx).

## On another machine

`walkbook cloud` does the training on a rented machine and brings the run back:

```
export RUNPOD_API_KEY=your-own-key
walkbook cloud robots/imago/imago.xml
```

It rents CPU cores from [RunPod](https://www.runpod.io) on your account, installs walkbook there,
sends the robot, prints the run as `train` does, fetches the policy and gives the machine back. It
says the price by the hour when it rents and about what the run came to at the end. Ctrl-c gives
the machine back too, and then nothing is fetched. `walkbook cloud --list` shows the machines
it rented that are still there and `walkbook cloud --stop ID` removes one. `--clip` with a recording does what `mimic`
does. The physics is on the CPU there as well, so what you rent is cores, not a GPU.

A machine of your own works the same way. With walkbook installed on it, run this there:

```
python -m walkbook.job
```

It prints a token and waits on port 8000 for one job. Then, from the Mac:

```
walkbook cloud robots/imago/imago.xml --at http://that-machine:8000 --token its-token
```

That is plain http, so keep it to your own network.

What I measured on 22 December 2026, with the cheapest 32 cores at $0.96 an hour: the machine was
up a minute after I asked. 300 updates of Imago took 24 minutes at 21 k steps a second and came to
about 41 cents. On the M4 Pro the same 300 take under 9 minutes. The physics was a little quicker
on the 32 cores than on the Mac. The learning, which is torch on the CPU, was four times slower.
The chip is whatever RunPod has free. The 32 cores were an EPYC 9655P each time. When I asked for
16 I was given an older EPYC 7713, and that did 9 k. I did not run the full 1500 there.

So it was not faster than my MacBook. Rent one to keep the laptop free, or because you have no Mac.

## Measured times

| chip | cores | memory | robot | robots x threads | updates | steps | steps per second | wall time |
|---|---|---|---|---|---|---|---|---|
| Apple M4 Pro | 10+4 | 48 GB | imago | 4096 x 10 | 1500 | 147 M | 59.0 k | 42.1 min |
| Apple M4 Pro | 10+4 | 48 GB | g1 | 4096 x 10 | 1500 | 147 M | 40.5 k | 62.0 min |
| AMD EPYC 9655P 96-Core Processor | 32 | 60 GB | imago | 4096 x 32 | 300 | 29 M | 21.2 k | 24.3 min |

The first two are my Mac. The third is the 32 rented cores from the section above, stopped at 300
updates. I do not know how long it takes on an M1, an Air or anything else. After a run, this
prints your row:

```
walkbook times runs/imago
```

Send it in a pull request and I will add it.

## The robots

**Imago** (`robots/imago`) is the humanoid I work on: 1.50 m, 49.5 kg in this model, with the legs
and waist driven and the upper body fixed. It is under the same licence as the code.

**Unitree G1** is not in the repo, the meshes are 34 MB. Get it from MuJoCo Menagerie, inside the
walkbook folder:

```
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
walkbook play robots/g1
walkbook train mujoco_menagerie/unitree_g1/g1.xml
```

It is how I check walkbook on a robot I did not build: no .toml, nothing set by hand. The full run
took 62 minutes. The policy in `robots/g1` walks 9.4 m in 20 seconds without a fall and ends 0.83 m
off its line. On the way there: after 7 minutes it stayed up but walked in a curve, after 15 it
walked 9.5 m and had turned 19 degrees.

It was trained on Menagerie as it was on 13 December 2026 (commit c78175e). If the model changes
there, the policy may not fit it any more.

I also ran `walkbook look` on other robots from Menagerie, to see what the reader makes of them.
That is reading, not training:

| robot | what it said |
|---|---|
| Unitree H1 | two legs of five joints. The model is drawn with straight legs, so the knees were bent |
| Booster T1 | two legs of six joints, the waist left out of the legs and held |
| Berkeley Humanoid | two legs. Its knee and ankle servos have kp 1, replaced by the rule |
| Unitree Go1, Go2 | four legs, diagonal pairs |
| ANYmal C, Robotis OP3 | read, but drawn with straight legs and no knee stop: it asks for a bent stance |
| Cassie | refused: with its closed linkages no body ends up on the floor |

## How it works

- Physics is MuJoCo on the CPU, stepped for all robots at once by `mujoco.rollout` on a thread pool.
  4,096 robots, 200 physics steps a second, the policy acts 50 times a second.
- The policy is a small network (256, 256, 128). It sees the turning rate, the direction of gravity,
  the command, the stride clock, joint angles and speeds, and its last action. It answers with joint
  targets around the stance.
- PPO with the usual settings. A second network that also sees the true speed and the feet is used
  for learning only.
- Each robot is one of 64 slightly different copies: other friction, masses, joint damping and
  gains. So the walk does not depend on one exact model.
- The exported page runs the same model in MuJoCo's WebAssembly build and the policy in plain
  JavaScript.

## Licence

MIT. MuJoCo is Apache-2.0 from Google DeepMind. The exported page loads MuJoCo and three.js (MIT)
from jsDelivr. The G1 model belongs to Unitree, BSD-3-Clause, by way of MuJoCo Menagerie.
