@echo off
rem Opens X-AnyLabeling on the arm trial images (datasets\arms\images), label "arm", saves .json next to each image.
rem Log of the last start: tools\xanylabeling.log
cd /d "%~dp0"
start "X-AnyLabeling" /min cmd /c ""%~dp0tools\xanylabeling-venv\Scripts\xanylabeling.exe" --filename "%~dp0datasets\arms\images" --labels arm --nodata --autosave --no-auto-update-check > "%~dp0tools\xanylabeling.log" 2>&1"
