import test_field_fusion_observation as tests


for test_name in sorted(name for name in dir(tests) if name.startswith("test_")):
    getattr(tests, test_name)()
    print(f"PASS {test_name}")
