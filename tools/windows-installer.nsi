Unicode true
RequestExecutionLevel user
SetCompressor /SOLID lzma

!include "MUI2.nsh"
!include "x64.nsh"

!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\RusTuberV"

Name "RusTuberV ${VERSION}"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\Programs\RusTuberV"
InstallDirRegKey HKCU "${UNINSTALL_KEY}" "InstallLocation"

VIProductVersion "${VERSION}.0"
VIAddVersionKey /LANG=1033 "ProductName" "RusTuberV"
VIAddVersionKey /LANG=1033 "CompanyName" "RusTuberV"
VIAddVersionKey /LANG=1033 "FileDescription" "RusTuberV Windows x64 Setup"
VIAddVersionKey /LANG=1033 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=1033 "ProductVersion" "${VERSION}"
VIAddVersionKey /LANG=1033 "LegalCopyright" "RusTuberV contributors"

!define MUI_ICON "${__FILEDIR__}\..\assets\icons\rustuberv-app.ico"
!insertmacro MUI_PAGE_LICENSE "${PACKAGE}\RUNTIME-TERMS.txt"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"
!insertmacro MUI_LANGUAGE "Japanese"

Function .onInit
    ${IfNot} ${RunningX64}
        MessageBox MB_ICONSTOP "RusTuberV requires 64-bit Windows." /SD IDOK
        SetErrorLevel 1
        Abort
    ${EndIf}
FunctionEnd

Section "RusTuberV"
    SetOutPath "$INSTDIR"
    File /r "${PACKAGE}\*"
    IfErrors installFailed
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    CreateShortcut "$SMPROGRAMS\RusTuberV.lnk" "$INSTDIR\RusTuberV.exe"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "RusTuberV"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\RusTuberV.exe"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
    IfErrors installFailed
    Return
installFailed:
    SetErrorLevel 1
    Abort
SectionEnd

Section "Uninstall"
    !include "${REMOVE_LIST}"
    Delete "$INSTDIR\SHA256SUMS.txt"
    Delete "$INSTDIR\Uninstall.exe"
    Delete "$SMPROGRAMS\RusTuberV.lnk"
    DeleteRegKey HKCU "${UNINSTALL_KEY}"
    RMDir "$INSTDIR"
SectionEnd
