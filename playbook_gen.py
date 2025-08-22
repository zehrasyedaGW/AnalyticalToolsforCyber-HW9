def infer_playbook(top_contributors, is_dga):
    playbook = {
        "incident_type": "DGA Detection" if is_dga else "Legitimate Domain",
        "severity": "High" if is_dga else "Low",
        "actions": []
    }
    
    if is_dga:
        playbook["actions"] = [
            "1. Block domain at firewall/proxy",
            "2. Check for active connections to this domain",
            "3. Scan affected systems for malware",
            "4. Update threat intelligence feeds",
            "5. Monitor for similar patterns"
        ]
    else:
        playbook["actions"] = [
            "1. Document the analysis",
            "2. No immediate action required",
            "3. Continue monitoring"
        ]
    
    return playbook