from setuptools import setup, Extension

setup(
    ext_modules=[
        Extension(
            "torchising._native",
            ["torchising/native.c", "torchising/sparse.c"],
            depends=["torchising/loop.h"],
            optional=True,
        )
    ]
)
