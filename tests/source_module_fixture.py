"""Load a test subject from source without registering it in sys.modules."""

from importlib.util import module_from_spec, spec_from_file_location


def load_source_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
