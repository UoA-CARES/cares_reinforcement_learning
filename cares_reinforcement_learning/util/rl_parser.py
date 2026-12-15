import argparse
import ast
import inspect
import json
import logging
import os
import sys
from argparse import Namespace
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

import cares_reinforcement_learning.envs.configurations as cfg
from cares_reinforcement_learning.algorithm import configurations
from cares_reinforcement_learning.algorithm.configurations import (
    AlgorithmConfig,
    SubscriptableClass,
    TrainingConfig,
)

RECORDING_ENV_VARS = {
    "record_eval_video": "CARES_RECORD_EVAL_VIDEO",
    "save_eval_models": "CARES_SAVE_EVAL_MODELS",
}


def _environment_flag(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return 1
    if normalized in {"0", "false", "no", "off"}:
        return 0

    raise ValueError(
        f"Environment variable {name} must be a boolean value (0/1, true/false, yes/no, on/off); got {value!r}"
    )


# TODO command specific args
class RunConfig(SubscriptableClass):
    command: str
    data_path: str | None = None
    transfer_path: str | None = None
    run_name: str = ""
    checkpoint: str | None = None

    eval_seed: int | None = None
    episodes: int | None = None

    skip_prompts: bool = False


def is_pydantic_model(annotation: Any) -> bool:
    try:
        return issubclass(annotation, BaseModel)
    except TypeError:
        return False


def annotation_to_argparse_type(annotation: Any) -> type:
    """
    Convert a Pydantic v2 annotation into an argparse-compatible type function.
    """
    origin = get_origin(annotation)

    # Handle Optional[T] or Union[T, None]
    if origin is Union:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return annotation_to_argparse_type(args[0])
        return str

    # Handle list inputs
    if origin is list:
        elem_type = get_args(annotation)[0]
        return annotation_to_argparse_type(elem_type)

    # Handle dict / tuple by parsing literal input
    if origin in (dict, tuple):
        return ast.literal_eval

    # Basic built-in types
    if annotation in (int, float, str, bool):
        return annotation

    # Nested Pydantic configuration
    if is_pydantic_model(annotation):
        return ast.literal_eval

    # Fallback
    return str


class RLParser:
    def __init__(self) -> None:
        self.configurations: dict[str, Any] = {}

        self.environment_parser, self.sub_environment_parsers = (
            self._get_environment_parser()
        )

        self.environment_configurations: dict[str, type[cfg.GymEnvironmentConfig]] = {}
        for class_name, cls in inspect.getmembers(cfg, inspect.isclass):
            if (
                issubclass(cls, cfg.GymEnvironmentConfig)
                and cls != cfg.GymEnvironmentConfig
            ):
                self.environment_configurations[cls.gym] = cls

        self.algorithm_parser, self.sub_algorithm_parsers = self._get_algorithm_parser()

        self.algorithm_configurations: dict[str, type[AlgorithmConfig]] = {}
        for class_name, cls in inspect.getmembers(configurations, inspect.isclass):
            if issubclass(cls, AlgorithmConfig) and cls != AlgorithmConfig:
                self.algorithm_configurations[class_name] = cls

        self.args: dict[str, Any] = {}

        self.add_configuration("train_config", TrainingConfig)

    def _add_model(
        self,
        parser: argparse.ArgumentParser,
        model: type[BaseModel],
    ) -> None:
        fields = model.model_fields
        for name, field in fields.items():
            # Check for list type (or other iterable types)
            nargs = "+" if get_origin(field.annotation) is list else None

            # Default value handling
            if field.default is not PydanticUndefined:
                default_value = field.default
            elif field.default_factory is not None:
                default_value = field.default_factory()  # type: ignore
            else:
                default_value = None

            if model is TrainingConfig and name in RECORDING_ENV_VARS:
                # Resolve environment fallbacks after parsing so an explicit CLI
                # value is not blocked by an invalid environment value.
                default_value = argparse.SUPPRESS

            # argparse type resolution
            arg_type = annotation_to_argparse_type(field.annotation)

            parser.add_argument(
                f"--{name}",
                dest=name,
                type=arg_type,
                default=default_value,
                help=field.description,
                required=field.is_required(),  # type: ignore[arg-type]
                nargs=nargs,
            )

    @staticmethod
    def _apply_recording_environment_defaults(args: dict[str, Any]) -> None:
        for field_name, environment_name in RECORDING_ENV_VARS.items():
            if field_name not in args:
                default = int(TrainingConfig.model_fields[field_name].default)
                args[field_name] = _environment_flag(environment_name, default)

    def _get_environment_parser(
        self,
    ) -> tuple[argparse.ArgumentParser, argparse._SubParsersAction]:
        env_parser = argparse.ArgumentParser()

        sub_env_parsers = env_parser.add_subparsers(
            help="Select which gym you want to use",
            dest="gym",
            required=True,
        )

        for name, cls in inspect.getmembers(cfg, inspect.isclass):
            if (
                issubclass(cls, cfg.GymEnvironmentConfig)
                and cls != cfg.GymEnvironmentConfig
            ):
                name = cls.gym
                cls_parser = sub_env_parsers.add_parser(name, help=name)
                self._add_model(cls_parser, cls)

        return env_parser, sub_env_parsers

    def _get_algorithm_parser(
        self,
    ) -> tuple[argparse.ArgumentParser, argparse._SubParsersAction]:
        alg_parser = argparse.ArgumentParser()

        sub_alg_parsers = alg_parser.add_subparsers(
            help="Select which RL algorith you want to use",
            dest="algorithm",
            required=True,
        )

        for name, cls in inspect.getmembers(configurations, inspect.isclass):
            if issubclass(cls, AlgorithmConfig) and cls != AlgorithmConfig:
                name = name.replace("Config", "")
                cls_parser = sub_alg_parsers.add_parser(name, help=name)
                self._add_model(cls_parser, cls)

        return alg_parser, sub_alg_parsers

    def add_algorithm_config(self, algorithm_config: type[AlgorithmConfig]) -> None:
        name = algorithm_config.__name__.replace("Config", "")
        parser = self.sub_algorithm_parsers.add_parser(f"{name}", help=f"{name}")
        self._add_model(parser, algorithm_config)
        self.algorithm_configurations[algorithm_config.__name__] = algorithm_config

    def add_configuration(
        self, name: str, configuration: type[SubscriptableClass]
    ) -> None:
        self.configurations[name] = configuration

    def _parse_run_options(self, argv: list[str]) -> tuple[dict[str, Any], list[str]]:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--run-name", dest="run_name", default="")
        parser.add_argument("--skip-prompts", action="store_true")

        run_args, rest = parser.parse_known_args(argv)
        return vars(run_args), rest

    def _resolve_algorithm_config(self, config_data):
        if isinstance(config_data, AlgorithmConfig):
            return config_data

        if not isinstance(config_data, dict):
            return config_data

        algorithm = config_data.get("algorithm")
        if algorithm is None:
            return {
                key: self._resolve_algorithm_config(value)
                for key, value in config_data.items()
            }

        config_cls = self.algorithm_configurations.get(f"{algorithm}Config")
        if config_cls is None:
            return config_data

        resolved_data = {
            key: self._resolve_algorithm_config(value)
            for key, value in config_data.items()
        }

        return config_cls(**resolved_data)

    def parse_args(self) -> dict[str, SubscriptableClass]:
        parser = argparse.ArgumentParser(usage="<command> [<args>]")
        # Add an argument
        parser.add_argument(
            "command",
            choices=["train", "evaluate", "test", "resume", "transfer"],
            help="Commands to run this package",
        )

        # parse_args defaults to [1:] for args, but you need to
        # exclude the rest of the args too, or validation will fail
        cmd_arg = parser.parse_args(sys.argv[1:2])
        if not hasattr(self, f"_{cmd_arg.command}"):
            logging.error(f"Unrecognized command: {cmd_arg.command}")
            parser.print_help()
            sys.exit(1)

        # use dispatch pattern to invoke method with same name
        run_args, self.args = getattr(self, f"_{cmd_arg.command}")(sys.argv[2:])
        logging.debug(self.args)

        configs: dict[str, SubscriptableClass] = {}

        configs["run_config"] = RunConfig(command=cmd_arg.command, **run_args)

        configs["env_config"] = self.environment_configurations[f"{self.args['gym']}"](
            **self.args
        )

        for name, configuration in self.configurations.items():
            configuration = configuration(**self.args)
            configs[name] = configuration

        # algorithm_config = self.algorithm_configurations[
        #     f"{self.args['algorithm']}Config"
        # ](**self.args)
        algorithm_config_cls = self.algorithm_configurations[
            f"{self.args['algorithm']}Config"
        ]

        resolved_args = {
            key: self._resolve_algorithm_config(value)
            for key, value in self.args.items()
        }

        algorithm_config = algorithm_config_cls(**resolved_args)

        configs["alg_config"] = algorithm_config

        return configs

    def _cli(self, argv: list[str]) -> dict[str, Any]:
        parser = argparse.ArgumentParser()

        for _, configuration in self.configurations.items():
            self._add_model(parser, configuration)

        first_args, rest = parser.parse_known_args(argv)

        env_args, rest = self.environment_parser.parse_known_args(rest)
        alg_args, rest = self.algorithm_parser.parse_known_args(rest)

        if len(rest) > 0:
            logging.warning(
                f"Arugements not being passed properly and have been left over: {rest}"
            )

        args = vars(Namespace(**vars(first_args), **vars(env_args), **vars(alg_args)))
        self._apply_recording_environment_defaults(args)

        return args

    def _load_args_from_configs(self, data_path: str) -> dict[str, Any]:
        args: dict[str, Any] = {}

        with open(f"{data_path}/alg_config.json", encoding="utf-8") as f:
            algorithm_config = json.load(f)

        args.update(algorithm_config)

        with open(f"{data_path}/env_config.json", encoding="utf-8") as f:
            environment_config = json.load(f)

        args.update(environment_config)

        for name, _ in self.configurations.items():
            with open(f"{data_path}/{name}.json", encoding="utf-8") as f:
                config = json.load(f)
                args.update(config)

        self._apply_recording_environment_defaults(args)

        print(f"Loaded args from {data_path}: {args}")

        return args

    def _config(self, argv: list[str]) -> tuple[str, dict[str, Any]]:
        parser = argparse.ArgumentParser()

        required = parser.add_argument_group("required arguments")

        required.add_argument(
            "--data_path",
            type=str,
            required=True,
            help="Path to training configuration files - e.g. alg_config.json, env_config.json, train_config.json",
        )

        config_args = parser.parse_args(argv)

        data_path = config_args.data_path

        return data_path, self._load_args_from_configs(data_path)

    def _test(self, argv: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        run_args, remaining_args = self._parse_run_options(argv)

        parser = argparse.ArgumentParser()

        required = parser.add_argument_group("required arguments")

        required.add_argument(
            "--data_path",
            type=str,
            required=True,
            help="Path to testing configuration files - e.g. alg_config.json, env_config.json, train_config.json",
        )

        required.add_argument(
            "--eval_seed",
            type=int,
            required=True,
            help="Seed to use for testing trained models against",
        )

        required.add_argument(
            "--episodes",
            type=int,
            required=True,
            help="Number of evaluation episodes to run",
        )

        parser.add_argument(
            "--checkpoint",
            type=str,
            default=None,
            help="Checkpoint directory within models/ to test (default: final, then best, then latest checkpoint)",
        )

        test_args = parser.parse_args(remaining_args)

        model_args = self._load_args_from_configs(test_args.data_path)

        run_args.update(vars(test_args))

        return run_args, model_args

    def _evaluate(self, argv: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        run_args, remaining_args = self._parse_run_options(argv)
        data_path, model_args = self._config(remaining_args)

        run_args["data_path"] = data_path

        return run_args, model_args

    def _train(self, argv: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        run_args, remaining_args = self._parse_run_options(argv)

        parser = argparse.ArgumentParser()

        parser.add_argument(
            "load",
            choices=["cli", "config"],
            help="Set training configuration from CLI or config files",
        )

        load_args, remaining_args = parser.parse_known_args(remaining_args)

        if load_args.load == "cli":
            args = self._cli(remaining_args)
        else:
            data_path, args = self._config(remaining_args)
            run_args["data_path"] = data_path

        return run_args, args

    def _transfer(self, argv: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Parse a new training run initialised from previously trained model weights.

        The transfer path points directly to the folder containing the saved model
        data. Training configuration is provided exactly as for `train`, using either:

            transfer --transfer_path <path> cli ...
            transfer --transfer_path <path> config --data_path <path>
        """
        parser = argparse.ArgumentParser(add_help=False)

        parser.add_argument(
            "--transfer_path",
            type=str,
            required=True,
            help="Exact path to folder containing model data to initialise from",
        )

        transfer_args, remaining_args = parser.parse_known_args(argv)

        # Transfer otherwise behaves exactly like a new training run
        run_args, model_args = self._train(remaining_args)

        run_args["transfer_path"] = transfer_args.transfer_path

        return run_args, model_args

    def _resume(self, argv: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        run_args, remaining_args = self._parse_run_options(argv)

        parser = argparse.ArgumentParser()

        parser.add_argument(
            "--data_path",
            type=str,
            required=True,
            help="Path to training files - e.g. alg_config.json, env_config.json, train_config.json",
        )

        resume_args = parser.parse_args(remaining_args)

        model_args = self._load_args_from_configs(resume_args.data_path)

        run_args.update(vars(resume_args))

        return run_args, model_args


## Example of how to use the RLParser for custom environments -
#  in this case the Example environment and task with Example algorithm


class ExampleHardwareConfig(SubscriptableClass):
    value: str = "rofl-copter"


def main():
    parser = RLParser()
    parser.add_configuration("hardware_config", ExampleHardwareConfig)
    configs = parser.parse_args()
    print(configs.keys())
    print(configs["env_config"])


if __name__ == "__main__":
    main()
