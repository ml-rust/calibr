; Calibr Studio per-user NSIS installer script
; Installs to $LOCALAPPDATA\Calibr with zero administrator privileges required.

Unicode True

!include "MUI2.nsh"

!ifndef VERSION
  !define VERSION "0.5.0"
!endif

!ifndef REPO_ROOT
  !define REPO_ROOT "..\.."
!endif

!ifndef BIN_DIR
  !define BIN_DIR "..\..\target\x86_64-pc-windows-msvc\release"
!endif

!ifndef OUT_FILE
  !define OUT_FILE "..\..\dist\calibr-${VERSION}-x86_64-setup.exe"
!endif

!define APP_NAME "Calibr Studio"
!define APP_PUBLISHER "ml-rust"
!define APP_URL "https://github.com/ml-rust/calibr"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Calibr"

Name "${APP_NAME} ${VERSION}"
OutFile "${OUT_FILE}"
InstallDir "$LOCALAPPDATA\Calibr"
InstallDirRegKey HKCU "Software\Calibr" "InstallDir"
RequestExecutionLevel user
ShowInstDetails show
ShowUnInstDetails show

!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "Calibr Studio (required)" SecMain
  SectionIn RO

  SetOutPath "$INSTDIR"
  File "${BIN_DIR}\calibr-app.exe"
  File "${BIN_DIR}\calibr.exe"
  File "${REPO_ROOT}\LICENSE"
  File "${REPO_ROOT}\README.md"

  WriteUninstaller "$INSTDIR\Uninstall.exe"

  ; Start Menu shortcuts (per-user)
  CreateDirectory "$SMPROGRAMS\Calibr"
  CreateShortcut "$SMPROGRAMS\Calibr\Calibr Studio.lnk" "$INSTDIR\calibr-app.exe"
  CreateShortcut "$SMPROGRAMS\Calibr\Uninstall Calibr.lnk" "$INSTDIR\Uninstall.exe"

  ; Install path and Add/Remove Programs metadata under HKCU
  WriteRegStr HKCU "Software\Calibr" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "${APP_PUBLISHER}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "URLInfoAbout" "${APP_URL}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1

  ; Per-user .calibr file association under HKCU\Software\Classes
  WriteRegStr HKCU "Software\Classes\.calibr" "" "Calibr.Document"
  WriteRegStr HKCU "Software\Classes\.calibr" "Content Type" "application/x-calibr"
  WriteRegStr HKCU "Software\Classes\Calibr.Document" "" "Calibr 3D CAD Document"
  WriteRegStr HKCU "Software\Classes\Calibr.Document\DefaultIcon" "" "$INSTDIR\calibr-app.exe,0"
  WriteRegStr HKCU "Software\Classes\Calibr.Document\shell\open\command" "" '"$INSTDIR\calibr-app.exe" "%1"'

  ; Notify Explorer of file association update (SHCNE_ASSOCCHANGED = 0x08000000)
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
SectionEnd

Section "Uninstall"
  Delete "$INSTDIR\calibr-app.exe"
  Delete "$INSTDIR\calibr.exe"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"

  Delete "$SMPROGRAMS\Calibr\Calibr Studio.lnk"
  Delete "$SMPROGRAMS\Calibr\Uninstall Calibr.lnk"
  RMDir "$SMPROGRAMS\Calibr"

  DeleteRegKey HKCU "${UNINSTALL_KEY}"
  DeleteRegKey HKCU "Software\Calibr"
  DeleteRegKey HKCU "Software\Classes\.calibr"
  DeleteRegKey HKCU "Software\Classes\Calibr.Document"

  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
SectionEnd
