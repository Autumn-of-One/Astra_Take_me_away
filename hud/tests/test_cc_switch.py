'''独立 API 抽测的离线隔离回归；仅用临时假配置、假密钥和模拟进程，不联网。'''
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astra_watch import TARGET
from dubias_local import Detection, ModelBankRun, ProbeError


def write_config(home, provider='gateway', base_url='https://gateway.example.invalid/v1', *,
                 active=None, wire_api='responses', fields=()):
    lines = [f'model_provider = {json.dumps(provider if active is None else active)}',
             f'[model_providers.{provider}]']
    if base_url is not None:
        lines.append(f'base_url = {json.dumps(base_url)}')
    if wire_api is not None:
        lines.append(f'wire_api = {json.dumps(wire_api)}')
    lines.extend(fields)
    (home / 'config.toml').write_text('\n'.join(lines) + '\n', encoding='utf-8')


class IndependentApiRouteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.home = root / 'codex'
        self.home.mkdir()
        self.url = 'https://gateway.example.invalid/v1'
        self.secret = 'fixture-only-independent-api-key-not-real'
        self.env_name = 'CC_TEST_GATEWAY_KEY'

    def configure_route(self, auth):
        fields = ['requires_openai_auth = false']
        if auth == 'experimental_bearer_token':
            fields.append('experimental_bearer_token = ' + json.dumps(self.secret))
        elif auth == 'env_key':
            fields.append('env_key = ' + json.dumps(self.env_name))
        else:
            raise AssertionError(auth)
        write_config(self.home, 'gateway', self.url, fields=fields)

    def mock_detection_runtime(self):
        return (patch('dubias_local.native_codex', return_value='mock-codex'),
                patch('dubias_local.cli_version', return_value=''),
                patch('dubias_local._native_options', return_value=False),
                patch('dubias_local.KillJob'),
                patch('dubias_local.subprocess.Popen'))

    def test_detection_independent_routes_both_api_key_modes_without_auth_file(self):
        for auth in ('experimental_bearer_token', 'env_key'):
            with self.subTest(auth=auth):
                self.configure_route(auth)
                if (self.home / 'auth.json').exists():
                    (self.home / 'auth.json').unlink()
                native, version, options, job, popen = self.mock_detection_runtime()
                with patch.dict(os.environ, {self.env_name: self.secret}, clear=False), \
                        native as make_codex, version as get_version, options as native_options, \
                        job as kill_job, popen as spawn:
                    task = Detection(effort='medium', home=self.home, provider='gateway',
                                     target=TARGET, independent=True)
                    try:
                        spawn.assert_called_once()
                        args = spawn.call_args.args[0]
                        self.assertEqual(args[args.index('--parallel') + 1], '1')
                        env = spawn.call_args.kwargs['env']
                        route = json.loads(env['ASTRA_PROVIDER'])
                        self.assertEqual(route['name'], 'gateway')
                        self.assertEqual(route['wire_api'], 'responses')
                        self.assertEqual(route['base_url'], self.url)
                        self.assertIs(route['requires_openai_auth'], False)
                        self.assertEqual(route['env_key'], 'ASTRA_PROVIDER_API_KEY')
                        self.assertEqual(env['ASTRA_PROVIDER_API_KEY'], self.secret)
                        self.assertNotIn(self.secret, env['ASTRA_PROVIDER'])
                        self.assertNotIn(self.secret, ' '.join(map(str, args)))
                        self.assertFalse((self.home / 'auth.json').exists())
                    finally:
                        task.close()

    def test_independent_command_construction_keeps_secret_out_of_cli_argv(self):
        import worker
        for auth in ('experimental_bearer_token', 'env_key'):
            with self.subTest(auth=auth):
                self.configure_route(auth)
                if (self.home / 'auth.json').exists():
                    (self.home / 'auth.json').unlink()
                native, version, options, job, popen = self.mock_detection_runtime()
                with patch.dict(os.environ, {self.env_name: self.secret}, clear=False), \
                        native as make_codex, version as get_version, options as native_options, \
                        job as kill_job, popen as spawn:
                    task = Detection(effort='medium', home=self.home, provider='gateway',
                                     target=TARGET, independent=True)
                    try:
                        args = list(spawn.call_args.args[0])
                        child_env = dict(spawn.call_args.kwargs['env'])
                    finally:
                        task.close()
                self.assertNotIn(self.secret, ' '.join(map(str, args)))
                proc = MagicMock()
                proc.poll.return_value = 0
                proc.communicate.return_value = (b'', b'')
                with patch.dict(os.environ, child_env, clear=True), \
                        patch('worker.subprocess.Popen', return_value=proc) as cli, \
                        patch('worker.KillJob'):
                    worker.collect({'codex-cli-path': 'mock-codex', 'model': TARGET,
                                    'timeout': 3, 'effort': 'medium'}, {'prompt': 'HELLO'})
                cli.assert_called_once()
                argv = cli.call_args.args[0]
                self.assertIsInstance(argv, list)
                self.assertNotIn(self.secret, ' '.join(map(str, argv)))
                self.assertNotIn(self.secret, json.dumps(child_env['ASTRA_PROVIDER']))

    def test_modelbank_independent_accepts_api_route_without_login_and_passes_flag_to_detection(self):
        for auth in ('experimental_bearer_token', 'env_key'):
            with self.subTest(auth=auth):
                self.configure_route(auth)
                if (self.home / 'auth.json').exists():
                    (self.home / 'auth.json').unlink()
                with patch.dict(os.environ, {self.env_name: self.secret}, clear=False), \
                        patch('dubias_local.subprocess.Popen') as spawn, \
                        patch('dubias_local.KillJob'):
                    job = ModelBankRun(home=self.home, provider='gateway', effort='high',
                                       target=TARGET, independent=True)
                    try:
                        spawn.assert_called_once()
                        bridge_args = spawn.call_args.args[0]
                        bridge_env = spawn.call_args.kwargs['env']
                        self.assertIn('--run-bank', bridge_args)
                        self.assertNotIn(self.secret, ' '.join(map(str, bridge_args)))
                        self.assertNotIn(self.secret, str(bridge_env))
                        self.assertFalse((self.home / 'auth.json').exists())
                        prompts = [f'Choose {n} integers from 1 to 355. Write each independently and separate the numbers by spaces. Output only numbers.'
                                   for n in (302, 318, 325)]
                        text = (json.dumps(dict(set='a1b2c3d4-1234abcd-12345678', answers=[''] * 3))
                                + json.dumps(dict(prompts=prompts)))
                        (job.root / 'questions.txt').write_text(text, encoding='utf-8')
                        spawn.return_value.poll.return_value = None
                        with patch('dubias_local.Detection') as detect:
                            self.assertFalse(job.step())
                        self.assertIs(detect.call_args.kwargs.get('independent'), True)
                        self.assertEqual(detect.call_args.kwargs.get('provider'), 'gateway')
                    finally:
                        job.close()

    def test_independent_rejects_conflicting_auth_declarations_before_spawn(self):
        env_key = 'env_key = ' + json.dumps(self.env_name)
        bearer = 'experimental_bearer_token = ' + json.dumps(self.secret)
        cases = [
            ('both credentials', ['requires_openai_auth = false', env_key, bearer]),
            ('native auth with bearer', ['requires_openai_auth = true', bearer]),
            ('missing requires flag with bearer', [bearer]),
            ('native auth with env_key', ['requires_openai_auth = true', env_key]),
            ('missing requires flag with env_key', [env_key]),
            ('non-boolean requires flag', ['requires_openai_auth = "false"', env_key]),
            ('extra custom headers', ['requires_openai_auth = false', env_key,
                                      'http_headers = { X-Fake = "fixture" }']),
        ]
        for label, fields in cases:
            with self.subTest(conflict=label):
                write_config(self.home, 'gateway', self.url, fields=fields)
                if (self.home / 'auth.json').exists():
                    (self.home / 'auth.json').unlink()
                native, version, options, job, popen = self.mock_detection_runtime()
                with patch.dict(os.environ, {self.env_name: self.secret}, clear=False), \
                        native as make_codex, version as get_version, options as native_options, \
                        job as kill_job, popen as spawn:
                    with self.assertRaises(ProbeError):
                        Detection(effort='medium', home=self.home, provider='gateway',
                                  target=TARGET, independent=True)
                    spawn.assert_not_called()
        self.configure_route('env_key')
        native, version, options, job, popen = self.mock_detection_runtime()
        with patch.dict(os.environ, {self.env_name: self.secret}, clear=False), \
                native as make_codex, version as get_version, options as native_options, \
                job as kill_job, popen as spawn:
            with self.assertRaises(ProbeError):
                Detection(effort='medium', home=self.home, provider='different-route',
                          target=TARGET, independent=True)
            spawn.assert_not_called()

    def test_independent_requires_usable_configured_credentials(self):
        self.configure_route('env_key')
        if (self.home / 'auth.json').exists():
            (self.home / 'auth.json').unlink()
        native, version, options, job, popen = self.mock_detection_runtime()
        with patch.dict(os.environ, {self.env_name: ''}, clear=False), \
                native as make_codex, version as get_version, options as native_options, \
                job as kill_job, popen as spawn:
            with self.assertRaises(ProbeError):
                Detection(effort='medium', home=self.home, provider='gateway',
                          target=TARGET, independent=True)
            spawn.assert_not_called()
        write_config(self.home, 'gateway', self.url, fields=[
            'requires_openai_auth = false', 'experimental_bearer_token = ""'])
        native, version, options, job, popen = self.mock_detection_runtime()
        with native as make_codex, version as get_version, options as native_options, \
                job as kill_job, popen as spawn:
            with self.assertRaises(ProbeError):
                Detection(effort='medium', home=self.home, provider='gateway',
                          target=TARGET, independent=True)
            spawn.assert_not_called()

    def test_independent_does_not_bypass_official_openai_login(self):
        (self.home / 'config.toml').write_text('model_provider = "openai"\n', encoding='utf-8')
        native, version, options, job, popen = self.mock_detection_runtime()
        with native as make_codex, version as get_version, options as native_options, \
                job as kill_job, popen as spawn:
            for provider in ('', 'openai'):
                with self.subTest(provider=provider):
                    with self.assertRaises(ProbeError):
                        Detection(effort='medium', home=self.home, provider=provider,
                                  target=TARGET, independent=True)
            spawn.assert_not_called()
            with self.assertRaises(ProbeError):
                ModelBankRun(home=self.home, provider='openai', effort='high',
                             target=TARGET, independent=True)
            spawn.assert_not_called()

    def test_default_automatic_paths_do_not_opt_in_to_independent_api_routes(self):
        for auth in ('env_key', 'experimental_bearer_token'):
            with self.subTest(auth=auth):
                self.configure_route(auth)
                if (self.home / 'auth.json').exists():
                    (self.home / 'auth.json').unlink()
                native, version, options, job, popen = self.mock_detection_runtime()
                with patch.dict(os.environ, {self.env_name: self.secret}, clear=False), \
                        native as make_codex, version as get_version, options as native_options, \
                        job as kill_job, popen as spawn:
                    with self.assertRaises(ProbeError):
                        Detection(effort='medium', home=self.home, provider='gateway', target=TARGET)
                    spawn.assert_not_called()
        (self.home / 'auth.json').write_text('fixture')
        self.configure_route('experimental_bearer_token')
        native, version, options, job, popen = self.mock_detection_runtime()
        with native as make_codex, version as get_version, options as native_options, \
                job as kill_job, popen as spawn:
            with self.assertRaises(ProbeError):
                Detection(effort='medium', home=self.home, provider='gateway', target=TARGET)
            spawn.assert_not_called()
        (self.home / 'auth.json').unlink()
        self.configure_route('env_key')
        with patch.dict(os.environ, {self.env_name: self.secret}, clear=False), \
                patch('dubias_local.subprocess.Popen') as spawn, \
                patch('dubias_local.KillJob'):
            with self.assertRaises(ProbeError):
                ModelBankRun(home=self.home, provider='gateway', effort='high', target=TARGET)
            spawn.assert_not_called()

    def test_guard_refuses_independent_api_routes_even_with_a_local_login_file(self):
        (self.home / 'auth.json').write_text('fixture')
        self.configure_route('env_key')
        for independent in (False, True):
            for action in ('hello', 'probe'):
                with self.subTest(independent=independent, action=action):
                    native, version, options, job, popen = self.mock_detection_runtime()
                    with patch.dict(os.environ, {self.env_name: self.secret}, clear=False), \
                            native as make_codex, version as get_version, options as native_options, \
                            job as kill_job, popen as spawn:
                        with self.assertRaises(ProbeError):
                            Detection(effort='low', home=self.home, provider='gateway',
                                      target=TARGET, guard_action=action,
                                      independent=independent)
                        spawn.assert_not_called()

    def test_custom_native_auth_without_base_url_keeps_parallel_three(self):
        write_config(self.home, 'custom', None, fields=('requires_openai_auth = true',))
        (self.home / 'auth.json').write_text('fixture')
        native, version, options, job, popen = self.mock_detection_runtime()
        with native as make_codex, version as get_version, options as native_options, \
                job as kill_job, popen as spawn:
            task = Detection(effort='medium', home=self.home, provider='custom', target=TARGET)
            try:
                spawn.assert_called_once()
                args = spawn.call_args.args[0]
                self.assertTrue(task.native_url)
                self.assertEqual(args[args.index('--parallel') + 1], '3')
            finally:
                task.close()
