"""Tests only: a stand-in for google.colab (Drive is a local folder; no secrets)."""


class _Drive:
    def mount(self, path, **kwargs):
        return None


class _UserData:
    def get(self, key):
        raise KeyError(key)


drive = _Drive()
userdata = _UserData()
