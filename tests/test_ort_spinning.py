import sys
import types

from stillstage import prep


class _Options:
    def __init__(self):
        self.entries = {}
        self.inter_op_num_threads = 0
        self.intra_op_num_threads = 0
        self.graph_optimization_level = 99

    def add_session_config_entry(self, key, value):
        self.entries[key] = value

    def get_session_config_entry(self, key):
        if key not in self.entries:
            raise RuntimeError(f'SessionOptions does not have configuration with key: {key}')
        return self.entries[key]


class _Inner:
    def __init__(self, options, path='model.onnx', providers=('CPUExecutionProvider',)):
        self._options, self._model_path, self._providers = options, path, list(providers)

    def get_session_options(self):
        return self._options

    def get_providers(self):
        return self._providers


class _Session:
    def __init__(self, name, options, providers):
        self.model_name, self.providers = name, providers
        self.inner_session = _Inner(options, providers=providers)


def _install(monkeypatch, new_session, inference_session=None):
    ort = types.SimpleNamespace(SessionOptions=_Options,
                                InferenceSession=inference_session or
                                (lambda path, sess_options, providers: _Inner(sess_options, path, providers)))
    monkeypatch.setitem(sys.modules, 'onnxruntime', ort)
    monkeypatch.setitem(sys.modules, 'rembg', types.SimpleNamespace(new_session=new_session))
    monkeypatch.delenv('STILLSTAGE_ORT_SPINNING', raising=False)


def _off(name):
    return [{'model': name, 'session.intra_op.allow_spinning': '0', 'session.inter_op.allow_spinning': '0'}]


def test_rembg_with_sess_opts_gets_spinning_off(monkeypatch):
    def new_session(name, *args, sess_opts=None, providers=None, **kwargs):
        return _Session(name, sess_opts if sess_opts is not None else _Options(), providers)
    _install(monkeypatch, new_session)
    monkeypatch.setenv('OMP_NUM_THREADS', '3')
    session = prep._new_session('u2net', ['CPUExecutionProvider'])
    assert prep.spin_settings(session) == _off('u2net')
    assert session.inner_session.get_session_options().intra_op_num_threads == 3


def test_older_rembg_without_sess_opts_keeps_default_and_says_so(monkeypatch):
    def new_session(name, providers=None, *args, **kwargs):
        return _Session(name, _Options(), providers)
    def never(*a, **k):
        raise AssertionError('no second graph may be built')
    _install(monkeypatch, new_session, never)
    session = prep._new_session('u2net', ['CPUExecutionProvider'])
    assert prep.spin_settings(session) == [{'model': 'u2net', 'session.intra_op.allow_spinning': None,
                                            'session.inter_op.allow_spinning': None,
                                            'note': 'default kept: rembg new_session has no sess_opts'}]


def test_unexpected_readback_error_is_kept_not_mapped_to_default():
    class Odd(_Options):
        def get_session_config_entry(self, key):
            raise RuntimeError('something else')
    sess = _Session('u2net', Odd(), ['CPUExecutionProvider'])
    got = prep.spin_settings(sess)[0]
    assert got['session.intra_op.allow_spinning'] == {'error': 'RuntimeError', 'message': 'something else'}


def test_opt_out_keeps_onnxruntime_default(monkeypatch):
    def new_session(name, providers=None, *args, **kwargs):
        return _Session(name, _Options(), providers)
    _install(monkeypatch, new_session)
    monkeypatch.setenv('STILLSTAGE_ORT_SPINNING', '1')
    session = prep._new_session('u2net', ['CPUExecutionProvider'])
    assert prep.spin_settings(session)[0]['session.intra_op.allow_spinning'] is None


def test_readback_reports_errors_instead_of_guessing():
    broken = types.SimpleNamespace(model_name='x', inner_session=None)
    assert prep.spin_settings([broken]) == [{'model': 'x', 'error': 'AttributeError'}]
