"""Passwords and keys that stand behind a name in small letters: ~/.aws/credentials, .npmrc, .netrc, YAML, TOML, JSON, XML and code. All made up."""

import json
import time

import pytest

from lookafter import _keys

A, P = "CkhvMdgaKjIg8xQ2w9PzR4tY7uI1oL3sD5fG6hJ0", "Zq7!gz4FkQ1okTxW"
S = "Fw/oG+" + A * 5  # as long as Amazon's session tokens
NAMED = [
    "[default]\naws_access_key_id = none\naws_secret_access_key = {A}\nregion = eu-west-1",
    "//registry.npmjs.org/:_authToken={A}\nsave-exact=true",
    "machine git.example.com login me password {P}\nmachine other",
    "machine git.example.com\n  login me\n  password {P}\n",
    "db:\n  user: app\n  password: {P}\n  port: 5432",
    "api_key: {A}  # for the search",
    "client_secret: '{A}'",
    'password = "{P}"\ndebug = true',
    '{{"type": "web", "client_secret": "{A}", "id": 1}}',
    '{{"SecretAccessKey":"{A}","Version":1}}',
    '{{"access_token": "{A}", "refresh_token": "{A}", "expires_in": 3600}}',
    'client = Client(api_key="{A}", retries=5)',
    "connect(user='app', password='{P}')",
    'password: str = "{P}"',
    "config :app, secret_key: \"{A}\", password => '{P}'",
    "<server><username>me</username><password>{P}</password></server>",
    "GET /files?page=2&access_token={A}&sort=asc",
    "db.password={P}\r\ndb.user=app",
    "The password: {P}",
    "aws_secret_access_key = {A} and then more words",
    "aws_session_token = {S}\nregion = eu-west-1",
    "secret_key_base: {A}",
    "users:\n- name: me\n  user:\n    token: {A}\n",
    'token = "{A}"',
    '{{"auths": {{"https://index.docker.io/v1/": {{"auth": "{A}=="}}}}}}',
    "x-auth-token: {A}",
    "postgresql://host/db?user=me&password={P}",
    "BasicAuth(login='me', password='{P}', encoding='latin1')",
    "401 Client Error: Unauthorized for url: https://api.example.com/v1/x?api_key={A}",
    "Client error '403 Forbidden' for url 'https://api.example.com/v1/x?page=1&key={A}'",
    "https://api.example.com/v1/x?key={A}&sort=asc",
    "https://hooks.example.com/x?token={A}&sort=asc",
    "AccountName=me;AccountKey={S}==;EndpointSuffix=example.net",
    "    client-key-data: {S}\n",
    "environment:\n  DB_PASSWORD: {P}\n  API_KEY: {A}\n",
    '{{"env": {{"GITHUB_TOKEN": "{A}", "API_KEY": "{A}", "id": 1}}}}',
]
ORDINARY = [
    "password = get_password()\npassword = getpass.getpass('Password: ')\nself.client_secret = client_secret\nuser.password=other.password2, api_key=os.environ[\"API_KEY\"], secret=settings.SECRET_1",
    'api_key: str = Field(..., description="Your key")\npassword: Optional[str] = None\ndef login(password: str, secret2: bytes) -> None: ...',
    "secret = base64.b64decode(raw)\naccess_token = self._get_token_v2(user)\naws_secret_access_key=s3_aws_secret_access_key,\napi_key = v1_api_key\n",
    "password: ${DB_PASSWORD_1}, password: $DB_PASSWORD_1, password: {{ vault_password1 }}, password=<your-password-1>, password=%DB_PASS_1%, api_key: {api_key_2}, api_key=os.environ/API_KEY_2",
    '{"type": "object", "properties": {"password": {"type": "string", "minLength": 8}, "api_key": {"type": "string"}}, "required": ["password", "api_key"]}',
    '{"password": "must have 8 characters", "secret": "required", "api_key": "not-needed", "access_token": null, "client_secret": "********"}',
    "secret_name: web-tls-2024\npassword_file: /run/secrets/db1\nsecret: /run/secrets/database\npassword_min_length: 12345678\nsecretKeyRef: api2-keys-v3\napi_key_id: key_01abcdefgh23",
    "next_token: abc123def456ghi789jkl, max_tokens = 100000000, cache_key = user_12_34_56_78_90, primary_key: order_2024_000123, public_key = abc12345678",
    "arn:aws:secretsmanager:eu-west-1:123456789012:secret:MyTestDatabase-a1b2c3",
    'if (e.type==="password"&&t.accessToken===n1.accessToken2) {} else if password == other1234: pass',
    "api_key: os.environ/E2B_API_KEY\ngenerateAccessToken: https://cloud.example.com/iam/docs/v1/rest2\nlogger.debug('oauth_token: server=%s', x)\nhttp://<user>:<password>@proxy-host2:80",
    "token = tokenizer.decode(ids)\ntoken_type: bearer\n\"token_count\": 1234567890\nauthor = 'Ann Example 2024'\npartition_key = 'pk_2024_customers_eu'\nkey = \"customerSegment2024\"\ntoken = request.headers['X-Token-2']",
    '{"NextContinuationToken": "1w41l63U0xa8q7smH50vCxyTQqdxo69O3EmK", "ClientRequestToken": "a8ca07e4-61ec-4399-99f4-19853801bcd5", "next_token": "AbCd1234EfGh5678IjKl9012"}',
    "secret_access_key: AuthSandboxStaticConfigSecretAccessKey\nAPI_KEY: ${API_KEY_2}, DB_PASSWORD: required, TOKEN: settings.TOKEN_1, SEARCH_KEY: _win32typing.PyIID_2024a",
    "https://x.example/list?key=pk_2024_customers_eu&sort_key=created_at_2024, https://x.example/list?key=customerSegment2024&key=2024/01/photo1.jpg",
    "Forgot password? Reset it at https://example.com/reset2024. secrets: 3, password: [key hidden]",
]


def deep(text):
    """As it is, as JSON, and as JSON in JSON."""
    return text, json.dumps(text), json.dumps(json.dumps(text)), json.dumps({"content": [{"text": text}]}, ensure_ascii=False)


@pytest.mark.parametrize("text", NAMED)
def test_a_key_behind_its_name(text):
    for full in deep(text.format(A=A, P=P, S=S)):
        hidden = _keys.hide(full)
        assert A not in hidden and P not in hidden and "[key hidden]" in hidden
        if full != text.format(A=A, P=P, S=S):
            json.loads(hidden)
        assert _keys.hide(hidden) == hidden
    names = [w for w in ("region", "save-exact", "machine other", "port: 5432", "# for the search", "debug", '"id": 1', "Version", "expires_in", "retries=5", "user='app'", "</password></server>", "sort=asc", "db.user", "EndpointSuffix=example.net", "environment") if w in text]
    assert all(name in _keys.hide(text.format(A=A, P=P, S=S)) for name in names)


@pytest.mark.parametrize("text", ORDINARY)
def test_what_only_talks_about_a_password_stays(text):
    for full in deep(text):
        assert _keys.hide(full) == full


@pytest.mark.parametrize("password", ['a"b1234567', "a\\b1234567", "a'b12345678", "ab12345678\\", "é12345678é", "a/b+1234567", "\\\\12345678"])
def test_the_json_stays_whole(password):
    for value in ({"password": password, "x": 1}, {"text": json.dumps({"password": password, "x": 1})}, {"text": json.dumps({"text": json.dumps({"password": password, "x": 1})})}):
        got = json.loads(_keys.hide(json.dumps(value)))
        while "text" in got:
            got = json.loads(got["text"])
        assert got["x"] == 1 and "2345" not in got["password"]


@pytest.mark.parametrize("part", ["password", "password=", "password: ", 'password"', 'password = "a', "secret_key_key_key", "password\\\\\\\\", "api_key=a1", "login x password ", "login password ", "token=ab1cd2ef3gh4ij5kl6mn7 ", 'PASSWORD": "', "auth: "])
def test_that_stays_quick(part):
    text = part * (1_000_000 // len(part))
    start = time.process_time()
    _keys.hide(text)
    assert time.process_time() - start < 5
