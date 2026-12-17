"""OpenFisca tax-benefit case environment."""

__all__ = ['OpenFiscaTaxEnv', 'TaskRows', 'generate_case', 'task_row']


def __getattr__(name):
    if name == 'OpenFiscaTaxEnv':
        from .environment import OpenFiscaTaxEnv
        return OpenFiscaTaxEnv
    if name in ('TaskRows', 'generate_case', 'task_row'):
        from . import tasks
        return getattr(tasks, name)
    raise AttributeError(name)
