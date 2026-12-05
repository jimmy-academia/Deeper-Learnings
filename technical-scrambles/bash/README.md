# Bash settings from the Solid workstation

The two Bash examples document the December 2026 workstation settings.
They are intended for an interactive Bash shell on Linux.

- [`~/.bashrc`](bashrc.md) loads the aliases and Bash completion and keeps the display setting configured by the session.
- [`~/.bash_aliases`](bash_aliases.md) contains directory shortcuts, tmux and GPU helpers, the working-directory prompt, and the asynchronous Git status display.
- [`~/.bash_cdd` example](bash_cdd.md) shows how to configure a local directory shortcut. `scd` lists, updates, and removes shortcuts.

Choose the sections you need. Set `CUDA_HOME` and `UV_CACHE_DIR` locally if the host uses them. Set `BASH_START_IN_WORKSPACE=1` and define `cdd` to enable the optional startup greeting and directory change.

The tmux and GPU helpers use their corresponding Linux tools. The Git prompt uses a background fetch when a repository has a remote. Earlier versions of the alias layout are available in this directory’s Git history.
