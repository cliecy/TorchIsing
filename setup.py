from setuptools import setup, Extension

setup(
    ext_modules=[
        Extension("torchising._dense_bins", ["torchising/dense_bins.c"], optional=True),
        Extension(
            "torchising._native",
            ["torchising/native.c", "torchising/sparse.c"],
            depends=["torchising/loop.h"],
            optional=True,
        ),
        Extension("torchising._breakout", ["torchising/breakout.cpp", "torchising/elite.cpp"], optional=True),
        Extension("torchising._structure", ["torchising/structure.cpp"], optional=True),
        Extension("torchising._flow", ["torchising/flow.cpp"], optional=True),
        Extension("torchising._opening", ["torchising/opening.cpp"], optional=True),
        Extension("torchising._sprint", ["torchising/sprint.cpp"], optional=True),
        Extension("torchising._flash", ["torchising/flash.cpp"], optional=True),
    ]
)
