from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
ASSET_BASE_URL = (
    "https://raw.githubusercontent.com/wooyeolbaek/"
    "attention-map-diffusers/main/assets/"
)
PYPI_README = README.replace(
    "](./assets/",
    f"]({ASSET_BASE_URL}",
).replace(
    'src="./assets/',
    f'src="{ASSET_BASE_URL}',
).replace(
    "](LICENSE)",
    "](https://github.com/wooyeolbaek/attention-map-diffusers/blob/main/LICENSE)",
).replace(
    "](CITATION.cff)",
    "](https://github.com/wooyeolbaek/attention-map-diffusers/blob/main/CITATION.cff)",
)

setup(
    name="attention_map_diffusers",
    version="1.1.0",
    author="Wooyeol Baek, Seungyeol Baek",
    author_email="wooyeol.baek@yonsei.ac.kr, mbaek01@korea.ac.kr",
    description=(
        "Extract and visualize relation-aware attention maps from "
        "Hugging Face Diffusers image and video pipelines"
    ),
    long_description=PYPI_README,
    long_description_content_type="text/markdown",
    url="https://github.com/wooyeolBaek/attention-map-diffusers",
    project_urls={
        "Documentation": "https://github.com/wooyeolBaek/attention-map-diffusers#readme",
        "Source": "https://github.com/wooyeolBaek/attention-map-diffusers",
        "Issues": "https://github.com/wooyeolBaek/attention-map-diffusers/issues",
        "DOI": "https://doi.org/10.5281/zenodo.18304023",
    },
    license="MIT",
    license_files=["LICENSE"],
    packages=find_packages(exclude=("demo", "demo.*", "tests", "tests.*")),
    include_package_data=True,
    keywords=[
        "attention maps",
        "diffusers",
        "diffusion models",
        "interpretability",
        "text-to-image",
        "text-to-video",
        "video diffusion",
    ],
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=[
        "diffusers>=0.39,<0.40; python_version < '3.11'",
        "diffusers>=0.43.0; python_version >= '3.11'",
        "accelerate",
        "transformers>=4.57.0",
        "ftfy",
        "numpy",
        "Pillow",
        "torch>=2.5; python_version < '3.11'",
        "torch>=2.6; python_version >= '3.11'",
        "torchvision",
        "protobuf",
        "sentencepiece",
    ],
    extras_require={
        "dev": ["build", "pytest", "twine"],
    },
)
