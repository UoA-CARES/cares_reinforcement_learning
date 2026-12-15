--8<-- "include/glossary.md"
# Experiment Guide

This section provides a focused overview of how to use the CARES Reinforcement Learning framework from the command line. Here you'll find practical examples and explanations for running training, evaluation, testing, and plotting commands, as well as tips for customizing your experiments. Whether you're running quick tests or large-scale experiments, this guide will help you make the most of the CLI tools and configuration options.

!!! tip "Usage Guide"
    The library is configuration-driven, meaning most behaviour can be controlled through configuration files and command-line overrides rather than modifying code.

## Running Training and Evaluation

The main entry point is the `cares-rl` CLI command with the specific commands: 

- `train` - start a training sessions
- `resume` - resume a training session from a checkpoint (not deterministic)
- `evaluate` - re-run the evaluation of a training sessions
- `test` - test the trained model against a different seed over a given number of episodes

!!! note "Training Logs"
    All commands produce detailed logs for training and evaluation - see the [logging](./logging.md) for full details on the training logs. The default logging folder can be found under `~/cares_rl_logs/`

!!! tip "Command Help"
    Use `cares-rl -h` for help on all commands and options.

## Training an Agent (train)

The `train` command is used to start a new training session for a reinforcement learning agent in a specified environment. You can use either direct command line inputs (cli) overrides for quick experiments or configuration files (config) for full reproducibility. Below are examples for both approaches, along with tips for customizing your training runs.

The commands to choose whether to use the command line interface or configuration file approach:

- `cli` - read parameter overrides from the command line using the custom [rl_parser][rl-parser] arguement praser 
- `config` loads everything from config files for full reproducibility.

!!! tip "cli versus config"
    For quick experiments, use `cli` to change simple configuration parameters to key parameters and the defaults for the rest.
    
    For reproducibility, use the `config` and the configuration files which allow full control over all parameters for consistency between runs and allow you to configure an aglorithm's network architecture. 

### Command Line Input (cli)
The `cli` (command line input) mode lets you specify all training, environment, and algorithm parameters directly as command-line flags. This is ideal for quick experiments, prototyping, or when you want to override just a few settings without creating configuration files. 

!!! warning "cli limitations"
    The network architectures for a given algorithm can't be changed via command line - at least not in a nice convenient style. Use the `config` command for that instead.  

**Gym Envrionment**: Choose the Gym Envrionment and Task

```bash
cares-rl train cli --gym <GYM> --task <TASK>
```

**Algorithm**: Choose the algorithm and optionally override the default training parameters.

```bash
cares-rl train cli --gym <GYM> --task <TASK> <Algorithm> --<PARAMETER> <VALUE>
```

!!! tip "Algorithm Configurations"
    To find all configuration parameters for a given Algorithm you can find them in the [configurations file][config-file] under `<Algorithm>Config`.


**Example**: Train a DQN agent on CartPole-v1

The command below runs DQN setting the learning rate to 0.001, gamma to 0.99, and batch size to 32. 
```bash
cares-rl train cli --gym openai --task CartPole-v1 DQN --lr 0.001 --gamma 0.99 --batch_size 32
```

!!! tip "Configurations Saved"
    The full training configurations are saved into the training logs for future reference - default location `~/cares_rl_logs/<ALGORITHM>`

!!! tip "Enable future Resume"
    In order to enable the resume feature for a given experiment you need to manually enable `--save_train_checkpoints 1`

### Configuration Files (config)

The `config` mode allows you to specify all experiment parameters in structured JSON configuration files, rather than on the command line. This approach is ideal for reproducible research, large-scale experiments, or when you want to precisely control every aspect of your environment, algorithm, and training setup.

All parameters, including advanced options like network architectures, optimizer settings, and environment details, can be set in the config files. The CLI will load these files and use them for the entire run, ensuring consistency and repeatability.

**Data Path structure:** The command will read the three files from the provided path: 
```
~/my_experiment/
    train_config.json
    env_config.json
    alg_config.json
```

**Example: Running with config files**

The command below runs the training as defined by the configuration files detailed above. 
```bash
cares-rl train config --data_path ~/my_experiment/
```

!!! tip "Generating Configuration Files"
    You can generate JSON files manually, or use a previous run's output as a template for new experiments.

!!! tip "Defaults Override Unspecificed Parameters"
    Not all parameters need to be defined in the config files - defaults will be automatically used where parameters are not defined in the config file. 

    The custom recording tool will generate the complete configuration files in the logging directory.

***Example train_config.json:** provides the configuration parameters for the runners. 

The `train_config.json` provides the configuration parameters that setup the training runners.

```json
{
    // The independent seeds to train on - in series or parallel
    "seeds": [10,20,30,40,50], 
    // The number of seeds to run in parallel at a given time
    "max_workers": 3,

    // The number of training steps between evaluations
    "number_steps_per_evaluation": 10000, 
    // The number of episodes to run per evaluation
    "number_eval_episodes": 10, 
    // Whether to record a video of the first evaluation episode
    "record_eval_video": 1, 
    // Whether to save a model snapshot for each evaluation
    "save_eval_models": 1,

    // Whether to record training checkpoints in order to resume training
    "save_train_checkpoints": 1,
    // How frequently to save checkpoint data (in episodes)
    "checkpoint_interval": 1, 

    // Whether to display the environment during training
    "display": 0 
}
```

Evaluation videos and per-evaluation model snapshots are enabled by default. The `CARES_RECORD_EVAL_VIDEO` and `CARES_SAVE_EVAL_MODELS` environment variables provide defaults when the corresponding CLI option or configuration-file value is not supplied. Set either variable to `0` to disable that output; explicit CLI/config settings take precedence. Disabling evaluation model snapshots does not disable best (`highest_reward`) or final model saves, or resumable training checkpoints.

!!! tip "Training Configuration"
    The training configuration is found in the [Algorithm Configurations file][config-file]

***Example env_config.json:** provides the configuration parameters for the training envrionment.

The `env_config.json` can  be used to configure any parameters that are exposed by the gym environment - e.g. change reward functions, state space settings, or other internal modes. The standard parameters for all gym envrionments configure the image observation if it is required by an Algorithm. 

```json
{
    // The gym environemnt to load
    "gym": "dmcs",
    
    // DMCS specific parameter to set the task domain
    "domain": "ball_in_cup", 
    // The name of the task to train on
    "task": "catch",  
    
    // Image observation parameters
    "frames_to_stack": 3, 
    "frame_width": 84, "frame_height": 84, "grey_scale": 0, 

    // fps controls the output for the evaluation recording
    "record_video_fps": 30,
}
```

!!! tip "Environment Configurations"
    All Gym configurations can be found under the [Envrionment configuration file][envs-config].

***Example alg_config.json:** provides the configuration parameters for the algroithm. 

The `alg_config.json` can be used to override the desired algoithm parameters and the architecture of its networks through the [MLPConfig][config-file] interface. For full instructions on how to configure the `MLPConfig` please read the instructions under [MLP Configuration](./mlp_configuration.md).  

```json
{
  // Configuration for SAC
  "algorithm": "SAC",

  // Parameter Overrides for SAC
  "actor_lr": 0.0003,
  "critic_lr": 0.0003,
  "alpha_lr": 0.0003,

  "tau": 0.005,
  "reward_scale": 1.0,
  "log_std_bounds": [-20.0, 2.0],
  
  // Modifications to the networks can be placed here
  // using the custom MLPConfig definitions
  
  // Actor configuration for SAC here we define the equivalent of:
  // actor = nn.Sequential(
  //         nn.Linear(observation_size, 256),
  //         nn.ReLU(),
  //         nn.Linear(256, 256),
  //         nn.ReLU(),
  //         nn.Linear(256, num_actions),
  //     )
  "actor_config": {
    "layers": [
      {
        "layer_category": "trainable",
        "layer_type": "Linear",
        "out_features": 256,
        "params": {}
      },
      {
        "layer_category": "function",
        "layer_type": "ReLU",
        "params": {}
      },
      {
        "layer_category": "trainable",
        "layer_type": "Linear",
        "in_features": 256,
        "out_features": 256,
        "params": {}
      },
      {
        "layer_category": "function",
        "layer_type": "ReLU",
        "params": {}
      }
    ]
  },

  // Critic configuration for SAC here we define the equivalent of:
  // critic = nn.Sequential(
  //         nn.Linear(observation_size, 256),
  //         nn.ReLU(),
  //         nn.Linear(256, 256),
  //         nn.ReLU(),
  //         nn.Linear(256, num_actions),
  //     )

  "critic_config": {
    "layers": [
      {
        "layer_category": "trainable",
        "layer_type": "Linear",
        "out_features": 256,
        "params": {}
      },
      {
        "layer_category": "function",
        "layer_type": "ReLU",
        "params": {}
      },
      {
        "layer_category": "trainable",
        "layer_type": "Linear",
        "in_features": 256,
        "out_features": 256,
        "params": {}
      },
      {
        "layer_category": "function",
        "layer_type": "ReLU",
        "params": {}
      },
      {
        "layer_category": "trainable",
        "layer_type": "Linear",
        "in_features": 256,
        "out_features": 1,
        "params": {}
      }
    ]
  }
}
```

!!! tip "Algorithm Configurations"
    The algorithm configurations are found in the [Algorithm Configurations file][config-file]

### Resuming Training (resume)

The `resume` command allows you to continue training from a previously saved checkpoint. This is useful if training was interrupted, or if you want to further improve a model without starting from scratch. The resume function loads all configuration and model state from the specified training directory. For resuming to work, you must have enabled checkpoint saving during the original training run (e.g., `--save_train_checkpoints 1`) - the defualt setting is `0` as it increases the log storage significantly.

!!! tip "Extending Training"
    You can adjust the number of additional steps or other parameters in the config files before resuming if desired - for example increase the max training steps in the configuration files to extend the training on a previously finished experiment.

**Example: Resume training from a checkpoint**

Training will continue from the last saved checkpoint - `--save_train_checkpoints 1` must have been set on the experiment for this to work.

```bash
cares-rl resume --data_path my_experiment/
```

!!! warning "Resume is not Deterministic"
    The resume command is not guaranteed to be fully deterministic, but it will restore the model, optimizer, and training state as closely as possible.

### Transferring a Trained Model (transfer)

The `transfer` command starts a **new training run** using learned model weights from an existing saved model. Unlike `resume`, transfer does not continue the previous training state. Optimizers, replay or rollout memory, training counters, normalizer state, and exploration schedules are initialized as a fresh run while the learned networks are loaded from the selected source model.

The `--transfer_path` must point to the **exact model folder** containing the saved model files. The command does not infer a seed, checkpoint, evaluation step, or `final` directory from a higher-level experiment path. For example, a completed run may use a source such as `.../models/final`.

Transfer uses the same `cli` or `config` training configuration interface as a normal `train` command. This allows the new run to use a different environment or reward configuration while retaining the learned model initialization.

**Example: Transfer using command-line configuration**

```bash
cares-rl transfer --transfer_path <PATH_TO_MODEL_FOLDER> cli --gym openai --task CartPole-v1 DQN
```

**Example: Transfer using configuration files**

```bash
cares-rl transfer --transfer_path <PATH_TO_MODEL_FOLDER> config --data_path ~/my_experiment/
```

!!! note "Transfer vs. Resume"
    `resume` restores the saved training state and continues the previous run. `transfer` creates a fresh run and loads the learned model weights only.

!!! tip "Initial Transfer Evaluation"
    Transfer runs perform an evaluation at training step `0` before any new updates. This records the behaviour of the transferred model before adaptation to the new run begins.

!!! tip "Multiple Seeds"
    When the new training configuration contains multiple seeds, each seed starts from the same model folder specified by `--transfer_path`, while all other training state is initialized independently for that seed.

!!! warning "CrossMARL"
    Generic transfer loading is not supported for `CrossMARL`. CrossMARL manages its fixed opponent/team models separately through their configured model paths.

## HPC Cluster Training

The `cares-rl-hpc` command provides an interface for submitting CARES RL training experiments to an HPC cluster using the [HPC Client](https://github.com/UoA-CARES/hpc-client). It allows experiments to be executed remotely using Docker containers while retaining the same training interface as the standard `cares-rl` command.

The HPC scheduler manages job queuing, worker assignment, execution, and output collection. Currently, the HPC interface supports training using direct command-line arguments (`train cli`).

!!! note "HPC Requirements"
    The HPC cluster must have the [HPC Client](https://github.com/UoA-CARES/hpc-client) installed and configured.
    
    Docker images must contain the required CARES RL version and environment dependencies. Local files and configurations are not automatically transferred to the cluster.

!!! warning "UoA CARES HPC Cluster"
    The CARES HPC cluster is utilised by UoA researchers and students. Access is restricted to registered users with valid credentials. Please contact the CARES team for access information - this is not a public HPC cluster.

### Submitting Training Jobs

Training jobs use the same arguments as the standard `cares-rl train cli` command, with additional HPC-specific options provided before `train`.

!!! note "Current Limitations"
    The HPC interface currently supports `train cli` only. Configuration-file training (`train config`), evaluation, testing, transfer, and resume commands are not yet supported through `cares-rl-hpc`.

    Docker images must contain the required CARES RL version and environment dependencies. Local files and configurations are not automatically transferred to the cluster.

**Example: Submit a TD3 training experiment**

```bash
cares-rl-hpc --image cares-rl:latest --runtime 12 train cli --gym openai --task HalfCheetah-v4 TD3
```

This submits a job to the scheduler with a maximum runtime of 12 hours, using the specified Docker image.

!!! tip "Docker Image Registry"
    The CARES private Docker registry prefix (`130.216.238.2:5500/`) is applied automatically. Use `--no-cares-registry` to use the image exactly as specified.

!!! tip "Skipping Interactive Prompts"
    The `--skip-prompts` argument is automatically included in the training command to prevent interactive prompts during HPC execution.

### HPC Configuration Options

| Argument | Description |
|---|---|
| `--image` | Docker image to execute. |
| `--no-cares-registry` | Disable the CARES private registry prefix to use an external image. |
| `--runtime` | Maximum job runtime in hours (default: `1`). |
| `--job-name` | Name of the submitted job (default: `cares-rl-training`). |
| `--dataset` | Required NAS dataset. Can be specified multiple times. |
| `--worker` | Restrict execution to specified worker IDs. Can be specified multiple times. |
| `--resumable` | Mark the job as resumable by the HPC scheduler. |
| `--dry-run` | Display the generated job specification without submitting it. |

!!! tip "Default Docker Image"
    The default image can be configured using the `CARES_RL_HPC_IMAGE` environment variable, avoiding the need to specify `--image` for every submission.

    ```bash
    export CARES_RL_HPC_IMAGE=cares-rl:latest
    ```

    By default, this resolves to `130.216.238.2:5500/cares-rl:latest`. Use `--no-cares-registry` to disable the private registry prefix.

!!! warning "HPC Resumability"
    The `--resumable` flag indicates that the HPC scheduler may interrupt and restart the job. CARES RL checkpoint restoration must be configured appropriately for training to resume rather than restart from the beginning. This is separate from the standard CARES RL `resume` command.

### Inspecting and Managing Jobs

The `--dry-run` option allows users to inspect the generated job specification before submission:

```bash
cares-rl-hpc --image cares-rl:latest --runtime 12 --dry-run train cli --gym openai --task HalfCheetah-v4 TD3
```

When submitted, the command returns the scheduler response, including the assigned job identifier.

Submitted jobs can be monitored and managed using the existing HPC client:

```bash
hpc-client jobs
hpc-client job <JOB_ID>
hpc-client logs <JOB_ID>
hpc-client wait <JOB_ID>
hpc-client cancel <JOB_ID>
```

The scheduler manages execution and collection of training outputs, allowing results to be accessed after completion.

## Evaluating Models (evaluate)
The `evaluate` command is used to re-run the evaluation phase of a completed or in-progress training run. This is useful for generating updated evaluation metrics, plots, or logs without re-running the entire training process. Evaluation uses the saved model evaluation checkpoints and configuration files from a previous run.

**Example: Evaluate a trained model**
```bash
cares-rl evaluate --data_path <PATH_TO_EXPERIMENT>
```

**What evaluation does:**

- Runs the evaluation loop as defined in your configuration (e.g., number of episodes, evaluation seeds, metrics).
- Produces updated evaluation logs, plots, and summary statistics in the output directory.
- Does not modify or continue training—evaluation is read-only and safe to run multiple times.

!!! tip "Post Training Evaluations"
    Use evaluation after training or resuming to generate consistent metrics and plots for comparison or publication.

    You can adjust evaluation parameters in the config files before running evaluation if you want to change the number of episodes or other settings.

## Test Models (test)

The `test` command evaluates a saved model on a specified evaluation seed for a chosen number of episodes. It is useful for assessing performance and generalization independently of training. Unlike `evaluate`, which runs through numbered training checkpoints, `test` runs one selected checkpoint per training seed.

**Example: Test a trained model with automatic selection**

```bash
cares-rl test --data_path <PATH_TO_TRAINING_DATA> --episodes <NUM_EPISODES_TO_RUN> --eval_seed <SEED>
```

By default, the checkpoint is selected in this order: `final`, then `best`, then the highest numbered checkpoint available.

**Example: Select a specific saved checkpoint**

```bash
# Best saved model
cares-rl test --data_path <PATH_TO_TRAINING_DATA> --episodes 100 --eval_seed 42 --checkpoint best

# Final saved model
cares-rl test --data_path <PATH_TO_TRAINING_DATA> --episodes 100 --eval_seed 42 --checkpoint final

# Checkpoint saved at step 100000
cares-rl test --data_path <PATH_TO_TRAINING_DATA> --episodes 100 --eval_seed 42 --checkpoint 100000
```

`--checkpoint` is optional and accepts the **name of a directory** inside `<PATH_TO_TRAINING_DATA>/<TRAINING_SEED>/models/`; it is not a full filesystem path. The selected directory must exist. For experiments containing multiple training seeds, `test` uses the same `--checkpoint` directory name for each seed.

For example, `--checkpoint best` selects:

```text
<PATH_TO_TRAINING_DATA>/
    alg_config.json
    env_config.json
    train_config.json
    <TRAINING_SEED>/
        models/
            best/       # selected
            final/
            100000/
```

**What testing does:**

- Loads the explicitly selected checkpoint, or chooses `final`, `best`, or the latest numbered checkpoint when `--checkpoint` is omitted.
- Runs the agent for `--episodes` episodes using `--eval_seed`.
- Produces test logs and results in a separate output directory.
- Does not modify the original model or continue training.

!!! tip "Best Practices for Testing"
    Use evaluation seeds distinct from training and periodic evaluation seeds when assessing generalization.

    Repeat testing with multiple evaluation seeds for more robust performance estimates, and use the same number of episodes for fair comparisons.

!!! note "Testing vs. Evaluation"
    **Evaluation** runs through numbered saved checkpoints to track performance across training steps.

    **Testing** runs one selected saved checkpoint per training seed (optionally chosen with `--checkpoint`) using the specified evaluation seed.

---8<-- "include/links.md"