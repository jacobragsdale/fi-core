"""An MSSQL login as a connection string, secure by default. Pure: standard library and pydantic only.

A source's table names its login with structured fields, or with a whole `connection_string`, never both. A secret store
then holds only credentials (`${WAREHOUSE_PWD}`), never a whole connection string. The structured form defaults to
`Encrypt=yes` and `TrustServerCertificate=no`; every value is quoted with ODBC brace escaping; and `options` can never
override the target, a credential or TLS. The string carries no `Driver` key: give one in `options` where needed."""

import re
from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, field_validator, model_validator

type Auth = Literal["entra", "entra_msi", "entra_interactive", "entra_device_code", "entra_integrated", "sql", "integrated"]

LOGIN_KEYS = frozenset({"server", "database", "port", "auth", "user", "password", "encrypt", "trust_server_certificate", "options"})
INHERITED = LOGIN_KEYS - {"auth", "user", "password"}
"""What a `write` table takes from its database's: where it is and how to reach it, never who logs in."""
_ENTRA = {
    "entra": "ActiveDirectoryDefault",
    "entra_msi": "ActiveDirectoryMSI",
    "entra_interactive": "ActiveDirectoryInteractive",
    "entra_device_code": "ActiveDirectoryDeviceCode",
    "entra_integrated": "ActiveDirectoryIntegrated",
}
"""Each Entra mode's ODBC `Authentication`. `entra` walks a credential chain, which on an Azure VM or Citrix VDI tries
IMDS before the Azure CLI; an explicit mode skips the chain."""
_RESERVED = frozenset(
    {
        "server",
        "address",
        "addr",
        "database",
        "uid",
        "pwd",
        "user",
        "password",
        "authentication",
        "trusted_connection",
        "trustedconnection",
        "integratedsecurity",
        "encrypt",
        "trustservercertificate",
        "servercertificate",
        "hostnameincertificate",
        "failover_partner",
        "failoverpartner",
        "accesstoken",
        "savefile",
        "serverspn",
        "networkaddress",
        "datasource",
        "initialcatalog",
        "userid",
        "dsn",
        "filedsn",
    }
)
"""Option keys that would change the target, the credentials or TLS, or load them from elsewhere."""
_OPTION_KEY = re.compile(r"^[A-Za-z0-9_]+$")
_SERVER_KEYS = ("server", "address", "addr", "data source", "network address")
_DATABASE_KEYS = ("database", "initial catalog")


def _yes_no(value: object) -> object:
    return ("yes" if value else "no") if isinstance(value, bool) else value


def _options(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _yes_no(item) if isinstance(item, bool) else str(item) if isinstance(item, int) else item for key, item in value.items()}
    return value


def quote(value: str) -> str:
    """`value` as an ODBC value: in `{...}`, with `}` doubled, only where it needs to be. NUL, CR and LF are refused."""
    if any(char in value for char in "\x00\r\n"):
        msg = "an ODBC connection-string value must not contain NUL, CR, or LF"
        raise ValueError(msg)
    if any(char in value for char in ";{}") or value != value.strip():
        return "{" + value.replace("}", "}}") + "}"
    return value


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    server: str = Field(min_length=1)
    database: str = Field(min_length=1)
    port: int | None = Field(default=None, ge=1, le=65535)
    auth: Auth | None = None
    """Default: `sql` when a user or password is given, else `entra`."""
    user: str | None = None
    password: str | None = None
    encrypt: Annotated[Literal["yes", "strict", "no"], BeforeValidator(_yes_no)] = "yes"
    trust_server_certificate: bool = False
    options: Annotated[dict[str, str], BeforeValidator(_options)] = {}

    @field_validator("server", "database")
    @classmethod
    def _stripped(cls, value: str) -> str:
        if not value.strip():
            msg = "must not be blank"
            raise ValueError(msg)
        return value.strip()

    @field_validator("options")
    @classmethod
    def _safe_options(cls, value: dict[str, str]) -> dict[str, str]:
        for key in value:
            if not _OPTION_KEY.match(key):
                msg = f"option key {key!r} must be letters, digits, and underscores"
                raise ValueError(msg)
            if key.lower() in _RESERVED:
                msg = f"option {key!r} would override the target, credentials, or TLS settings; use the structured field instead"
                raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _credentials(self) -> Login:
        given = self.user is not None or self.password is not None
        if self.mode == "sql":
            if not (self.user or "").strip() or self.password is None or self.password == "":
                msg = "auth 'sql' needs both a non-empty user and a non-empty password"
                raise ValueError(msg)
        elif given:
            msg = f"auth {self.mode!r} does not take a user or password; remove them, or set auth = 'sql'"
            raise ValueError(msg)
        return self

    @property
    def mode(self) -> Auth:
        return self.auth or ("sql" if self.user is not None or self.password is not None else "entra")

    def connection_string(self) -> str:
        target = self.server if self.port is None or "," in self.server else f"{self.server},{self.port}"
        if self.mode == "sql":
            login = [("UID", (self.user or "").strip()), ("PWD", self.password or "")]
        elif self.mode == "integrated":
            login = [("Trusted_Connection", "yes")]
        else:
            login = [("Authentication", _ENTRA[self.mode])]
        parts = [
            ("Server", target),
            ("Database", self.database),
            *login,
            ("Encrypt", self.encrypt),
            ("TrustServerCertificate", "yes" if self.trust_server_certificate else "no"),
            *self.options.items(),
        ]
        return ";".join(f"{key}={quote(value)}" for key, value in parts)


def connection_string(config: Mapping[str, object], *, parent: Mapping[str, object] | None = None) -> str:
    """The connection string of an MSSQL table, its `${VAR}`s already replaced: its `connection_string`, or its
    structured login. A `write` table passes its database's as `parent`, and inherits `INHERITED` from it (each
    replaced, not merged), never a credential; one that names no login at all is `parent`'s."""
    present = {key for key, value in config.items() if value is not None}
    if parent is not None and not present & (LOGIN_KEYS | {"connection_string"}):
        return connection_string(parent)
    if "connection_string" in present:
        if structured := sorted(present & LOGIN_KEYS):
            msg = f"MSSQL config sets both connection_string and {structured}; use one form or the other"
            raise ValueError(msg)
        raw = config["connection_string"]
        if not isinstance(raw, str) or not raw.strip():
            msg = "MSSQL connection_string must be a non-empty string"
            raise ValueError(msg)
        return raw
    merged = {key: value for key, value in (parent or {}).items() if key in INHERITED and value is not None}
    merged.update({key: config[key] for key in present & LOGIN_KEYS})
    try:
        return Login.model_validate(merged).connection_string()
    except ValidationError as error:
        msg = f"MSSQL login: {error}"
        raise ValueError(msg) from None


def target(connection_string: str) -> str:
    """`"<server>, database <database>"`, for logs and errors: never a credential. A part it cannot find is `<unknown>`."""
    server, database = _describe_raw(connection_string)
    return f"{server or '<unknown>'}, database {database or '<unknown>'}"


def _describe_raw(conn_str: str) -> tuple[str | None, str | None]:
    pairs = _parse_odbc(conn_str)
    server = next((pairs[key] for key in _SERVER_KEYS if pairs.get(key, "") != ""), None)
    database = next((pairs[key] for key in _DATABASE_KEYS if pairs.get(key, "") != ""), None)
    return server, database


def _parse_odbc(conn_str: str) -> dict[str, str]:
    """Lower-cased keys to values; stops at the first malformed pair so a broken string never echoes raw text."""
    pairs: dict[str, str] = {}
    index = 0
    while index < len(conn_str):
        equals = conn_str.find("=", index)
        if equals < 0:
            break
        key = conn_str[index:equals].strip().lower()
        index = equals + 1
        while index < len(conn_str) and conn_str[index] == " ":
            index += 1
        if conn_str.startswith("{", index):
            value_chars: list[str] = []
            index += 1
            while index < len(conn_str):
                if conn_str[index] == "}":
                    if conn_str.startswith("}}", index):
                        value_chars.append("}")
                        index += 2
                        continue
                    break
                value_chars.append(conn_str[index])
                index += 1
            else:
                break
            value = "".join(value_chars)
            index = conn_str.find(";", index + 1)
            index = len(conn_str) if index < 0 else index + 1
        else:
            end = conn_str.find(";", index)
            end = len(conn_str) if end < 0 else end
            value = conn_str[index:end].strip()
            index = end + 1
        if key:
            pairs[key] = value
    return pairs
