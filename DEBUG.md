# Debugging your python dependencies installation

The Docker image and recommended local runtime are **Python 3.11**. Prefer that over 3.13.

When running `pip install -r requirements.txt`, if you run into the following error during the build process for your `pandas` or `pillow` installation, a likely culprit is a conflict between the most recent python version (3.13) and the build scripts for these libraries:

```
Collecting pandas==2.1.4 (from -r requirements.txt (line 61))
  Using cached pandas-2.1.4.tar.gz (4.3 MB)
  Installing build dependencies ... done
  Getting requirements to build wheel ... done
  Installing backend dependencies ... done
  Preparing metadata (pyproject.toml) ... error
  error: subprocess-exited-with-error

  × Preparing metadata (pyproject.toml) did not run successfully.
  │ exit code: 1
  ╰─> [14 lines of output]
      + meson setup C:\Users\student\AppData\Local\Temp\pip-install-h0p7ug4i\pandas_2b6757fe28dd440289ddf3a78d7f7994 C:\Users\student\AppData\Local\Temp\pip-install-h0p7ug4i\pandas_2b6757fe28dd440289ddf3a78d7f7994\.mesonpy-cdmr1kjm\build -Dbuildtype=release -Db_ndebug=if-release -Db_vscrt=md --vsenv --native-file=C:\Users\student\AppData\Local\Temp\pip-install-h0p7ug4i\pandas_2b6757fe28dd440289ddf3a78d7f7994\.mesonpy-cdmr1kjm\build\meson-python-native-file.ini
      The system cannot find the file specified.
      The Meson build system
      Version: 1.2.1
      Source dir: C:\Users\student\AppData\Local\Temp\pip-install-h0p7ug4i\pandas_2b6757fe28dd440289ddf3a78d7f7994
      Build dir: C:\Users\student\AppData\Local\Temp\pip-install-h0p7ug4i\pandas_2b6757fe28dd440289ddf3a78d7f7994\.mesonpy-cdmr1kjm\build
      Build type: native build
      Project name: pandas
      Project version: 2.1.4
      Activating VS 17.14.23

      ..\..\meson.build:2:0: ERROR: Compiler cl cannot compile programs.

      A full log can be found at C:\Users\student\AppData\Local\Temp\pip-install-h0p7ug4i\pandas_2b6757fe28dd440289ddf3a78d7f7994\.mesonpy-cdmr1kjm\build\meson-logs\meson-log.txt
      [end of output]

  note: This error originates from a subprocess, and is likely not a problem with pip.
error: metadata-generation-failed

× Encountered error while generating package metadata.
╰─> pandas

note: This is an issue with the package mentioned above, not pip.
hint: See above for details.
```

To resolve, either downgrade your python installation by a version, or follow these steps to create a virtual environment with a local, downgraded version of python:

We will be using `uv`, a faster `pip` replacement made in Rust. It can create virtual environments with specific `python` versions in a way `pip` can't.

1. Install `uv` either [globally](https://docs.astral.sh/uv/#installation) or via python.

    ```
    pip install uv
    ```

    Note: If installed globally, use `uv` instead of `python -m uv`

2. Use `uv` to create a virtual environment:

```
python -m uv venv --python 3.11
```

3. Activate the venv:

```
.venv/Scripts/activate` # for windows
.venv/bin/activate      # for macOS/linux
```

4. Reinstall pip in the venv:

```
python -m ensurepip --upgrade
```

5. Install requirements in the venv
   (I reinstalled `uv` in the venv for faster install):

```
pip3 install -r requirements.txt
# OR
pip3 install uv
python -m uv pip install -r requirements.txt
# OR (if uv is installed globally)
uv pip install -r requirements.txt
```

1. Run `uvicorn` as normal:
   ```uvicorn api:app --reload`

Note that as with all python venvs, _every time you open a new console_, you **must run** `.venv/Scripts/activate` or its macOS equivalent to be able to run `uvicorn`
