from typing import ClassVar

class ErrorCode:
    NoTextError: ClassVar[int]
    FormatError: ClassVar[int]
    FileLoadError: ClassVar[int]
    DuplicateLangError: ClassVar[int]
    NeedLoadProfileError: ClassVar[int]
    CantDetectError: ClassVar[int]
    CantOpenTrainData: ClassVar[int]
    TrainDataFormatError: ClassVar[int]
    InitParamError: ClassVar[int]

class LangDetectException(Exception):
    code: int
    def __init__(self, code: int, message: str) -> None: ...
    def get_code(self) -> int: ...
