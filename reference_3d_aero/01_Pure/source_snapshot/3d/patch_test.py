import os
for py_file in ["/root/autodl-tmp/v5_2/test_final.py", "/root/autodl-tmp/v5_3/test_final.py", "/root/autodl-tmp/v5_4/test_final.py"]:
    with open(py_file, "r") as f:
        content = f.read()
    if "[Total]" not in content:
        patch = """    pd.DataFrame(summary_results).to_csv(summary_csv_path, index=False)
    print("=" * 152)
    print(f"[Done] saved trajectories and summary to: {out_dir}/\\n")
    df = pd.DataFrame(summary_results)
    if args.mode == "switch":
        g_m = df["Goal_Rate(%)"].mean()
        ca_m = df["Caught_Rate(%)"].mean()
        o_m = df["OOB_Rate(%)"].mean()
        t_m = df["Timeout_Rate(%)"].mean()
        s_m = df["Mean_Steps"].mean()
        sw_m = df.get("Mean_Switches", df["Mean_Steps"]*0).mean()
        m1_m = df.get("Mean_M1_Usage", df["Mean_Steps"]*0).mean()
        m2_m = df.get("Mean_M2_Usage", df["Mean_Steps"]*0).mean()
        fh_m = df.get("Mean_Forced_Holds", df["Mean_Steps"]*0).mean()
        print(f"[Total] {g_m:.2f}% | {ca_m:.2f}% | {o_m:.2f}% | {t_m:.2f}% | {s_m:.2f} | {sw_m:.2f} | {m1_m:.2f} | {m2_m:.2f} | {fh_m:.2f}")"""
        content = content.replace('    pd.DataFrame(summary_results).to_csv(summary_csv_path, index=False)\n    print("=" * 152)\n    print(f"[Done] saved trajectories and summary to: {out_dir}/\\n")', patch)
        with open(py_file, "w") as f:
            f.write(content)
