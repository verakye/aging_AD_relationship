import logging
import subprocess
import sys
from packaging.version import Version
from pathlib import Path

logger = logging.getLogger('AGING_AD')
logger.setLevel(logging.DEBUG)


def _get_git_head(path):
    """Aux function to read HEAD from git"""
    if not path.exists():
        raise ValueError('This path does not exist: {}'.format(path))
    command = ('cd {gitpath}; '
               'git rev-parse --verify HEAD').format(gitpath=path)
    process = subprocess.Popen(command,
                               stdout=subprocess.PIPE,
                               shell=True)
    proc_stdout = process.communicate()[0].strip()
    del process
    return proc_stdout


def get_versions(sys):
    """Import stuff and get versions if module

    Parameters
    ----------
    sys : module
        The sys module object.

    Returns
    -------
    module_versions : dict
        The module names and corresponding versions.
    """
    module_versions = {}
    for name, module in sys.modules.items():
        if '.' in name:
            continue
        if '_curses' == name:
            continue
        module_version = getattr(module, '__version__', None)
        if module_version is None: # Skip modules without __version__
            continue
            # module_version = None
        try:
            module_version = Version(module_version).vstring  # Ensure valid version format
        except Exception:
            module_version = str(module_version)  # Convert to string if Version() fails
        
        if 'git' in module_version:
            git_path = Path(module.__file__).resolve().parent
            head = _get_git_head(git_path)
            module_version += f'-HEAD:{head}'

        module_versions[name] = module_version
    return module_versions


def _safe_log(versions, name):
    if name in versions:
        logger.info(f'{name}: {versions[name]}')


def log_versions():
    versions = get_versions(sys)

    logger.info('===== Lib Versions =====')
    _safe_log(versions, 'python')
    _safe_log(versions, 'numpy')
    _safe_log(versions, 'pandas')
    _safe_log(versions, 'scipy')
    _safe_log(versions, 'sklearn')
    _safe_log(versions, 'nipype')
    _safe_log(versions, 'nilearn')
    _safe_log(versions, 'argparse')
    _safe_log(versions, 'ipython')
    _safe_log(versions, 'jupyter')
    _safe_log(versions, 'agingad')
    _safe_log(versions, 'datalad')
    _safe_log(versions, 'nest-asyncio')

    logger.info('========================')


def configure_logging(fname=None):
    finish_logging()
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    if fname is not None:
        fh = logging.FileHandler(fname, mode='a')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(formatter)
    logger.addHandler(ch)


def finish_logging():
    for h in list(logger.handlers):
        logger.removeHandler(h)


def raise_error(msg):
    logger.error(msg)
    raise ValueError(msg)


class LoggerWriter:
    # redirect stdout and stderr to the logger
    # log = logging.getLogger('foobar')
    # sys.stdout = LoggerWriter(log.debug)
    # sys.stderr = LoggerWriter(log.warning)
    def __init__(self, level):
        # self.level is really like using log.debug(message)
        self.level = level

    def write(self, message):
        # if statement reduces the amount of newlines that are
        # printed to the logger
        if message != '\n':
            self.level(message)

    def flush(self):
        # create a flush method so things can be flushed when
        # the system wants to. Not sure if simply 'printing'
        # sys.stderr is the correct way to do it, but it seemed
        # to work properly for me.
        self.level(sys.stderr)
