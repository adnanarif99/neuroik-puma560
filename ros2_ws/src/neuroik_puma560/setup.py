from glob import glob
from setuptools import setup

pkg = "neuroik_puma560"
setup(
    name=pkg, version="0.1.0", packages=[pkg],
    data_files=[("share/ament_index/resource_index/packages", ["resource/" + pkg]),
                ("share/" + pkg, ["package.xml"]),
                ("share/" + pkg + "/launch", glob("launch/*.py")),
                ("share/" + pkg + "/config", glob("config/*")),
                ("share/" + pkg + "/urdf", glob("urdf/*")),
                ("share/" + pkg + "/worlds", glob("worlds/*"))],
    install_requires=["setuptools"], zip_safe=True,
    entry_points={"console_scripts": [
        "ann_ik_node = neuroik_puma560.ann_ik_node:main",
        "demo_tasks = neuroik_puma560.demo_tasks:main",
    ]},
)
