"""Python entry point for configuration files and interactive subcommands."""
import sys


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in {"matter", "benchmark", "spherical", "rhfb"}:
        from .cli import main as command_main
        return command_main(arguments)
    from .configuration import main as configuration_main
    return configuration_main(arguments)
