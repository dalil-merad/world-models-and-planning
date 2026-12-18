# World Models and Model-Based Planning

This project builds on the starter code and assignment from the [Mila Robot Learning course](https://github.com/milarobotlearningcourse/robot_learning_2026).

## Reproducing the experiments

[Setup, launch commands, and output locations](../EXPERIMENTS.md) · [Homework requirements](hw2.md)

Run commands from the repository root. The experiment guide covers data and simulator setup, and [requirements.txt](../requirements.txt) lists the dependency pins. Run the tests with `python -m pytest hw2/tests`.

The goal of this homework was to explore model-based planning for robotic manipulation. Unlike behavior cloning or model-free reinforcement learning methods, model-based methods learn a "world-model", i.e. a model of how the states evolve with different actions, and then use this model to plan the best action sequence.

For this purpose, we used [LIBERO-Spatial](https://sites.google.com/view/liberobenchmark/home), a suite of ten simulated tabletop manipulation tasks. Every task asks the robot to place a black bowl on a plate. The scene contains two identical bowls, so the language instruction identifies which one to pick up by its location relative to other objects. The text goals for every task is structured as:

**"Pick up the black bowl [...] and place it on the plate"**

![Libero spatial tasks](../figures/libero_spatial_initial_states.png)

**Data and seeds.** The two world models and the Dreamer policy used the dense-reward LIBERO-Spatial dataset (`libero_spatial_dense`). For each run, we randomly split the offline data by whole demonstration with PyTorch split seed `42`, holding out 45 of 458 demonstrations for validation and using 413 for training. The training seed was `1337`. Both world-model runs also added online LIBERO rollouts to their training buffers throughout training. The collection intervals were chosen as to end-up with about 50-50 offline expert demonstrations and online rollouts.

**Simulator evaluation.** The main comparisons used all ten LIBERO-Spatial tasks (IDs 0–9), with one rollout per task from its first bundled benchmark initial state (index `0`) and a cap of 200 actions per episode. Each method therefore started from the same scene and robot state for a given task. The base evaluation seed was `0`, with per-episode seed `10000 * task_id + init_state_id`. The Simple policy's training-time evaluations also used initial state indices 1–4.

**Planning time.** We measured wall-clock time per action around the planner's forward call on an NVIDIA Orin GPU, synchronizing CUDA before and after the call. This includes input tensor transfers inside the timed call and excludes the simulator step and video recording.

## Part 1 — Simple World Model Planning

### Training losses and validation prediction error

![Simple train losses](../figures/simple_train_losses.png)

Pose loss fell from about 1.03 to 0.0047 on validation. Training reward loss kept falling, but validation reward loss reached its minimum of 0.149 at epoch 531 and ended at 0.167 at the last logged validation (epoch 991).

Using the epoch-1000 checkpoint on 45 held-out demonstrations, the one-step position MAE was 5.4 mm on X, 6.5 mm on Y, and 5.4 mm on Z. Reward MAE was 0.285. Each prediction starts from the recorded pose and action. The pose prediction is compared with the next recorded pose, and the reward is compared with the reward from that action.

![One-step position and reward predictions compared with a held-out demonstration](../figures/simple_validation_trajectory.png)

We notice that the SimpleModel is rather good at predicting next poses, but not so much at predicting rewards. 

### LIBERO success and planning cost

**Horizon sweep (100 candidates)**

| Horizon (steps) | Experiment | Train / eval seed | Success | Mean planning time (ms/action) |
|---:|---|---|---:|---:|
| 5 | `q1_horizon5` | 1337 / 0 | 0% (0/10) | 26.39 |
| 10 | `q1_horizon10` | 1337 / 0 | 0% (0/10) | 36.47 |
| 15 | `q1_horizon15` | 1337 / 0 | 0% (0/10) | 47.89 |

**Candidate sweep (horizon 10)**

| CEM candidates | Experiment | Train / eval seed | Success | Mean planning time (ms/action) |
|---:|---|---|---:|---:|
| 50 | `q1_samples50` | 1337 / 0 | 0% (0/10) | 37.14 |
| 100 | `q1_horizon10` | 1337 / 0 | 0% (0/10) | 36.47 |
| 200 | `q1_samples200` | 1337 / 0 | 0% (0/10) | 37.52 |


Planning time grew roughly linearly with the horizon, while increasing the number of candidates from 50 to 200 made little difference in our runs. The world model has to predict each state from the previous one, so it works through the horizon one step at a time. At each step, though, it can process all the candidate trajectories together in a batch, which the GPU handles efficiently. Success rate however remained null for every experiment which makes it impossible to quantify the effect of these ablations on planning quality.


### Failure case and reward relabeling

On the held-out demonstration, the predicted position follows the recorded motion fairly closely, while the predicted reward misses some of the changes in the recorded reward. One possible explanation is that the model only sees the end-effector pose and action. The gripper can follow a similar path after a successful grasp or a missed grasp, even though the bowl moves in only one of those cases. If the model gives those actions similar scores, CEM has little reason to prefer the sequence that actually moves the bowl.

We tested dense reward relabeling to give the model more feedback about progress during the demonstration. The dense-reward model still scored 0/10 in the CEM evaluation reported above. The success counts alone don't tell us whether relabeling changed how far the arm got in individual rollouts.

## Part 2 — Policy-Guided Planning

### Policy training and CEM initialization

![Simple policy train losses](../figures/simple_policy_train_losses.png)


As mentionned earlier, the Cross Entropy Method picks the first action sequence from N(0,1). A large number of action sequences need to be sampled to ensure at least a few of them are in the right direction and have higer rewards. That can be a rather inneficient process. With policy-guided CEM, the goal is to have a policy suggest the mean and standard deviation of the very first action sequence in the iterative CEM process. It is meant to refine the sample space and help reach better action sequences faster. The policy is trained using behavior cloning. It's targets during training are simply the expert actions and it is trained with a Negative Gaussian Log-Likelihood loss as the policy outputs mean and log std for the entire action sequence. 


### Success rate and planning time

| Method (experiment) | Train / eval seed | Success | Mean ms/action | Parameters (M) |
|---|---|---:|---:|---:|
| Random CEM (100) (q1_horizon10) | 1337 / 0 | 0/10 | 36.47 | 0.072 |
| Policy-guided CEM (50) (q2_policy_cem) | 1337 / 0 | 0/10 | 74.08 | 0.143 |
| Policy alone (q2_policy_only) | 1337 / 0 | 0/10 | 4.04 | 0.071 |

**Matched rollouts**

Each row shows the same LIBERO-Spatial task from benchmark initial state 0. Plain CEM uses 100 candidates and policy-guided CEM uses 50. Both use a horizon of 10.

| Task | Plain CEM | Policy-guided CEM | Policy alone |
|---:|:---:|:---:|:---:|
| 0 | ![Task 0, plain CEM](../figures/part2_q1_horizon10_task_0.gif) | ![Task 0, policy-guided CEM](../figures/part2_q2_policy_cem_task_0.gif) | ![Task 0, policy alone](../figures/part2_q2_policy_only_task_0.gif) |
| 2 | ![Task 2, plain CEM](../figures/part2_q1_horizon10_task_2.gif) | ![Task 2, policy-guided CEM](../figures/part2_q2_policy_cem_task_2.gif) | ![Task 2, policy alone](../figures/part2_q2_policy_only_task_2.gif) |
| 4 | ![Task 4, plain CEM](../figures/part2_q1_horizon10_task_4.gif) | ![Task 4, policy-guided CEM](../figures/part2_q2_policy_cem_task_4.gif) | ![Task 4, policy alone](../figures/part2_q2_policy_only_task_4.gif) |
| 6 | ![Task 6, plain CEM](../figures/part2_q1_horizon10_task_6.gif) | ![Task 6, policy-guided CEM](../figures/part2_q2_policy_cem_task_6.gif) | ![Task 6, policy alone](../figures/part2_q2_policy_only_task_6.gif) |
| 8 | ![Task 8, plain CEM](../figures/part2_q1_horizon10_task_8.gif) | ![Task 8, policy-guided CEM](../figures/part2_q2_policy_cem_task_8.gif) | ![Task 8, policy alone](../figures/part2_q2_policy_only_task_8.gif) |

In these rollouts, the arm often heads toward the plate before reaching the bowl. The policy’s movements look smoother, while plain CEM changes direction more abruptly. One possible reason is that CEM samples a fresh set of candidate trajectories each time it replans. We also noticed that the gripper looked nearly closed at the start. The joint readings showed that the simulator resets it partly open, while the expert demonstrations start with it nearly fully open. In our five original policy rollouts, the first command closed it further. We tried 15 warm-up steps with zero arm commands and an open-gripper command, then ran the same policy from the resulting state. In the Task 0 comparison below, the warmed-up policy reaches straight toward the middle of the table and keeps the gripper open during the approach. That supports the idea that the initial gripper opening affects the policy’s behavior. It would seem the model has learned that a partly closed gripper should be fully closed and when the gripper is fully closed (i.e. the bowl has been grasped in the expert demos), then it should head towards the plate. 

![Task 0 policy rollout, original reset on the left and open-gripper warm-up on the right](../figures/simple_policy_task_0_warmup.gif)

*Task 0 from benchmark initial state 0. Original reset on the left, 15-step open-gripper warm-up on the right.*

## Part 3 — DreamerV3 World Model

DreamerV3 is a model-based reinforcement learning algorithm that learns the dynamics of an environment in a latent space rather than directly in the observation space. Unlike the SimpleWorldModel used in Part 1, which predicts the next end-effector pose, DreamerV3 uses a Recurrent State-Space Model (RSSM) to represent the environment through a combination of a deterministic recurrent state, which captures information from past observations and actions, and a stochastic state, which allows the model to represent uncertainty.

![DreamerV3 recurrent state-space model](../figures/dreamerv3_rssm.svg)

The world model is trained to reconstruct observations, predict rewards and estimate episode continuation. Once trained, it can imagine future trajectories entirely in latent space without requiring new observations from the environment. While the original DreamerV3 uses these imagined trajectories to train an actor and a critic, we instead use them to evaluate candidate action sequences through CEM.

When the robot receives a camera frame, the RSSM first uses the previous latent state and the action that was actually taken to update its recurrent state. The image encoder turns the new frame into an embedding, and the posterior uses that embedding and the recurrent state to infer the current stochastic state. This gives CEM a starting state based on what the robot has actually seen.

During planning, CEM rolls each candidate action sequence forward from that state. There are no future images, so the RSSM samples its stochastic state from the prior at each step. The reward head scores the state reached after each action. CEM adds that reward to the candidate's return, then multiplies the weight on future rewards by the predicted probability that the episode continues. It uses those returns to select elites and update its sampling distribution.

### World-model training and imagined rollouts

![Dreamer train losses](../figures/dreamer_train_losses.png)

The figure above shows reconstruction, reward, continuation, dynamics KL, and representation KL for training and validation. We weighted reconstruction, reward, and continuation by 1.0 each, dynamics KL by 1.0, and representation KL by 0.1. The dynamics loss teaches the prior to match the posterior, and the representation loss regularizes the posterior toward the prior. Both KL losses use a one-nat floor per frame, so the optimizer has no incentive from those losses to push the KL below that threshold.

The KL curves went through three phases. Early on, prediction loss and KL both fell. One plausible explanation is that the model first learned coarse features, like the scene layout, that the prior could already predict fairly well. Both curves then flattened at one nat. Below that floor, the KL terms give no gradient for that frame, so the prediction losses can still push the posterior to encode more detail.

From roughly epoch 150 to 800, KL rose while prediction losses kept improving. The posterior sees the current image, so it can pick up details such as subtle object movement that are harder for the prior to infer from the previous state and action. Once the raw KL rises above one nat, the dynamics loss pushes the prior to catch up, and the representation loss pushes the posterior to stay predictable. The later plateau near nine nats suggests that this trade-off stabilized. We kept the loss weights fixed and did not run a loss-weight ablation.

### Image reconstruction

| | | |
|:---:|:---:|:---:|
| <img src="figures/dreamer_reconstruction_epoch_0001.png" alt="Input and reconstruction pairs at epoch 1" width="224"> | <img src="figures/dreamer_reconstruction_epoch_0441.png" alt="Input and reconstruction pairs at epoch 441" width="224"> | <img src="figures/dreamer_reconstruction_epoch_0871.png" alt="Input and reconstruction pairs at epoch 871" width="224"> |
| **Epoch 1** | **Epoch 441** | **Epoch 871** |

Each panel shows two input frames on the left and their reconstructions on the right. At epoch 1, the decoder mostly produces noise. By epoch 441, it reproduces the broad layout of the scene, including the cabinet, arm, tabletop, and plate. The epoch 871 examples look similar. The smaller objects are still blurry, and their edges are harder to distinguish than the cabinet or the arm.

The end-effector pose tells the model where the gripper is and how it is oriented. The image also shows where the bowl and plate are relative to the gripper and gives the model visual cues about whether the bowl has moved and how far along the objective we are. Those cues matter when the same arm motion can lead to different outcomes depending on where the bowl is or whether it was grasped.

We can also see that the decoder gets the arm’s general location but blurs its upper links. One plausible reason is that those links move across frames, while much of the scene stays fixed. If the latent state only captures the arm’s approximate configuration, the decoder’s squared pixel loss favors averaging over several plausible positions. That produces a soft outline where the real image would have sharp edges.

### DreamerV3 versus SimpleWorldModel

| Model (experiment) | Train / eval seed | Elapsed min (est.) | Final train loss | Last validation loss | Success |
|---|---|---:|---:|---:|---:|
| SimpleWorldModel (q1_dense_online) | 1337 / 0 | 469.39 | 0.07 | 0.17 | 0/10 |
| DreamerV3 (q3_dreamer_10tasks_online) | 1337 / 0 | 1287.61 | 50.59 | 49.43 | 0/10 |

DreamerV3 took about 21.5 hours to train, compared with 7.8 hours for SimpleWorldModel on the same hardware. With plain CEM, both models finished with 0 successes out of 10 LIBERO-Spatial tasks.

Both models started with 413 training demonstrations and 45 held-out demonstrations. SimpleWorldModel trained with up to 1,000 additional simulator trajectories, while DreamerV3 collected 220 before its run stopped. These counts are trajectories, which can differ in length. Because the online data budgets differed and neither model achieved a success in this comparison, we couldn’t determine which model was more sample efficient.

The final training losses measure different objectives. SimpleWorldModel’s 0.07 is the sum of the next-pose and reward prediction MSEs. DreamerV3’s 50.59 combines pixel reconstruction, reward prediction, episode continuation, and the weighted dynamics and representation KL losses. Each loss is useful for tracking its own training run, but the values are on different scales.

## Part 4 — Image-Based Policy

### Architecture and policy-guided imagination

![Dreamer policy train losses](../figures/dreamer_policy_train_losses.png)

We reused DreamerV3’s convolutional image encoder and kept the world model frozen during behavior cloning. The policy consumes Dreamer's latent state and tries to predict the actions of the expert. This let the policy use visual features the world model had already learned and work with the same latent state during both real observations and imagined rollouts. An alternative was to train a separate CNN directly on the demonstrations. That would let the encoder specialize in predicting expert actions, but during CEM we would need to decode imagined images or learn another way to feed the policy from Dreamer’s latent state.

At timestep $t$, Dreamer encodes the current image and updates the RSSM using that embedding and the previous action $a_{t-1}$. The policy takes the resulting recurrent and stochastic states, together with the projected goal embedding, and predicts a mean and log standard deviation for each action dimension. In behavior cloning, the target is the demonstrator’s action $a_t$ from that image. At the start of a training sequence, we initialize the latent state and use a zero previous action.

For policy-guided CEM, we first build a proposal by rolling the policy’s mean actions through the RSSM prior. At each imagined step, the policy reads the new latent state and supplies a mean and variance for that step. CEM then samples complete sequences from this proposal and scores them using Dreamer’s predicted rewards and continuation probabilities. The policy predicts one step at a time, so the planning horizon can be set independently at evaluation. We tested horizons of 5, 10, and 30 steps for the ten-task policy, with 100 candidates in each case. We execute the first action of the selected plan and replan after the next camera observation.

### Behavior-cloning rollouts

The image-based policy got closer to completing the manipulation than the pose-based SimpleWorldModel policy. With CEM disabled, Dreamer’s policy succeeded on 1 of 10 tasks, while the Simple policy succeeded on 0 of 10. The five rollouts below show that Dreamer’s policy can carry out much of the pick-and-place motion on its own, even when LIBERO does not count the result as a success. That suggests the image-conditioned RSSM posterior learned a latent state that carries useful information about the scene and the progress of the manipulation.

| Task 0 | Task 2 | Task 4 | Task 6 | Task 8 |
|:---:|:---:|:---:|:---:|:---:|
| ![Policy-only rollout for task 0](../figures/dreamer_bc_task_0.gif) | ![Policy-only rollout for task 2](../figures/dreamer_bc_task_2.gif) | ![Policy-only rollout for task 4](../figures/dreamer_bc_task_4.gif) | ![Policy-only rollout for task 6](../figures/dreamer_bc_task_6.gif) | ![Policy-only rollout for task 8](../figures/dreamer_bc_task_8.gif) |

### Final comparison

| Method (experiment) | Train / eval seed | Success | Mean ms/action | Parameters (M) |
|---|---|---:|---:|---:|
| Simple + Random CEM (q1_horizon10) | 1337 / 0 | 0/10 | 36.47 | 0.072 |
| Simple + Policy-guided CEM (q2_policy_cem100) | 1337 / 0 | 0/10 | 74.12 | 0.143 |
| Dreamer + Random CEM (q3_dreamer_10tasks_online) | 1337 / 0 | 0/10 | 146.31 | 65.723 |
| Dreamer + Policy-guided CEM (q4_dreamer_10tasks_policy_cem_n100_h10) | 1337 / 0 | 1/10 | 206.39 | 66.194 |

**Matched rollouts**

Each column shows the same LIBERO-Spatial task and benchmark initial state (index 0). All runs used a horizon of 10. Dreamer with random CEM used 50 candidates, and the other three runs used 100.

| Method | Task 1 | Task 3 | Task 6 | Task 7 | Task 9 |
|---|:---:|:---:|:---:|:---:|:---:|
| Simple + Random CEM | ![Simple + Random CEM, task 1](../figures/final_simple_cem_task_1.gif) | ![Simple + Random CEM, task 3](../figures/final_simple_cem_task_3.gif) | ![Simple + Random CEM, task 6](../figures/final_simple_cem_task_6.gif) | ![Simple + Random CEM, task 7](../figures/final_simple_cem_task_7.gif) | ![Simple + Random CEM, task 9](../figures/final_simple_cem_task_9.gif) |
| Simple + Policy-guided CEM | ![Simple + Policy-guided CEM, task 1](../figures/final_simple_guided_task_1.gif) | ![Simple + Policy-guided CEM, task 3](../figures/final_simple_guided_task_3.gif) | ![Simple + Policy-guided CEM, task 6](../figures/final_simple_guided_task_6.gif) | ![Simple + Policy-guided CEM, task 7](../figures/final_simple_guided_task_7.gif) | ![Simple + Policy-guided CEM, task 9](../figures/final_simple_guided_task_9.gif) |
| Dreamer + Random CEM | ![Dreamer + Random CEM, task 1](../figures/final_dreamer_cem_task_1.gif) | ![Dreamer + Random CEM, task 3](../figures/final_dreamer_cem_task_3.gif) | ![Dreamer + Random CEM, task 6](../figures/final_dreamer_cem_task_6.gif) | ![Dreamer + Random CEM, task 7](../figures/final_dreamer_cem_task_7.gif) | ![Dreamer + Random CEM, task 9](../figures/final_dreamer_cem_task_9.gif) |
| Dreamer + Policy-guided CEM | ![Dreamer + Policy-guided CEM, task 1](../figures/final_dreamer_guided_task_1.gif) | ![Dreamer + Policy-guided CEM, task 3](../figures/final_dreamer_guided_task_3.gif) | ![Dreamer + Policy-guided CEM, task 6](../figures/final_dreamer_guided_task_6.gif) | ![Dreamer + Policy-guided CEM, task 7](../figures/final_dreamer_guided_task_7.gif) | ![Dreamer + Policy-guided CEM, task 9](../figures/final_dreamer_guided_task_9.gif) |

Dreamer with policy-guided CEM was the only method in this comparison to succeed, completing 1 of 10 tasks. It was also the slowest at about 206 ms per action. SimpleWorldModel with plain CEM took about 36 ms per action and had far fewer parameters, but it failed all ten tasks. The runs used different amounts of online data, so this comparison gives us a clearer picture of the speed and complexity trade-offs than of sample efficiency.

What was very surprising is that adding CEM to the Dreamer policy did not improve its overall success rate. On the contrary, the policy alone seemed more "confident" in its actions than when used in conjuction with Dreamer for planning. Both the policy alone and policy-guided CEM succeeded on 1 of 10 tasks. One plausible explanation is that the policy already proposes reasonable motions, but CEM can only improve on them if the world model **reliably** scores better alternatives higher. Small reward prediction errors can accumulate over an imagined trajectory and make a worse sequence look better to the planner. The complexity of the reward function along with the inherent uncertainty of estimating it with a model make it very easy for CEM to end up ranking incorreclty choosing the wrong trajectory. 

## Conclusion

The biggest lesson from these experiments was that predicting the next step well is only part of what makes a model useful for planning. SimpleWorldModel tracked the end-effector position closely on held-out demonstrations, but its reward predictions were less accurate, and none of the CEM settings we tested completed a task. A longer horizon increased planning time without improving the observed success rate. We also found that the simulated gripper started partly open, while the demonstrations started with it nearly fully open. Opening it before handing control to the policy changed the arm’s approach, but all five retested rollouts still failed.

DreamerV3 took longer to train and plan with, but its image-based policy showed more progress on the manipulation itself. It completed one of ten tasks on its own, and several of the other rollouts showed recognizable parts of the pick-and-place motion. That suggests the RSSM learned visual information that was useful for choosing actions. Policy-guided CEM also completed one of ten tasks, so we saw no overall success gain from adding search in this evaluation.

If I were to continue this work, I’d focus on whether the world model gives higher predicted returns to actions that actually lead to better outcomes in the simulator. As it turns out,for CEM, the actions ranking matters just as much as predicting the next state. A model can reconstruct the scene or predict the next pose reasonably well and still give CEM the wrong signal about which action to take. I’d test that ranking across more starting states before spending more time increasing the horizon or the number of candidates.

I’d also try training an actor and critic on imagined rollouts, as in the original DreamerV3. The actor could learn which actions tend to work from each latent state, while the critic could estimate the payoff of actions whose benefits take longer to show up, like approaching the bowl before lifting it. That might make better use of the world model than running a fresh CEM search at every step.