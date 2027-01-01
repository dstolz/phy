"""Configuration utilities based on the traitlets package."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
from pathlib import Path
from textwrap import dedent

from phylib.utils._misc import ensure_dir_exists, phy_config_dir
from traitlets.config import Config, JSONFileConfigLoader, PyFileConfigLoader

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------


def load_config(path=None):
    """Load a Python or JSON config file and return a `Config` instance."""
    if not path:
        return Config()
    path = Path(path)
    if not path.exists():  # pragma: no cover
        return Config()
    file_ext = path.suffix
    logger.debug('Load config file `%s`.', path)
    if file_ext == '.py':
        config = PyFileConfigLoader(path.name, str(path.parent), log=logger).load_config()
    elif file_ext == '.json':
        config = JSONFileConfigLoader(path.name, str(path.parent), log=logger).load_config()
    return config


def _default_config(config_dir=None):
    """Default configuration Python file, with a plugin placeholder."""

    if not config_dir:  # pragma: no cover
        config_dir = Path.home() / '.phy'
    path = config_dir / 'plugins'
    return dedent(f"""
    # You can also put your plugins in ~/.phy/plugins/.

    from phy import IPlugin

    # Plugin example:
    #
    # class MyPlugin(IPlugin):
    #     def attach_to_controller(self, controller):
    #         # customize the GUI here
    #         pass

    c = get_config()
    c.Plugins.dirs = [{str(path)!r}]
    """)


def load_master_config(config_dir=None):
    """Load a master Config file from the user configuration file (by default, this is
    `~/.phy/phy_config.py`)."""
    config_dir = config_dir or phy_config_dir()
    path = config_dir / 'phy_config.py'
    # Create a default config file if necessary.
    if not path.exists():
        ensure_dir_exists(path.parent)
        logger.debug('Creating default phy config file at `%s`.', path)
        # traitlets reads config files as UTF-8, whatever the locale encoding.
        path.write_text(_default_config(config_dir=config_dir), encoding='utf-8')
    assert path.exists()
    try:
        return load_config(path)
    except Exception as e:  # pragma: no cover
        logger.error(e)
        return {}


def save_config(path, config):
    """Save a Config instance to a JSON file."""
    import json

    config['version'] = 1
    with open(path, 'w') as f:
        json.dump(config, f)
