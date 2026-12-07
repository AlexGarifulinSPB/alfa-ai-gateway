Feature: Internal network access to the AI gateway

  Scenario: Open the gateway only to selected internal networks
    Given the gateway port and internal source networks
    When the firewall configuration is applied
    Then only TCP access to the gateway port is allowed for those sources

  Scenario: Roll back gateway firewall access
    Given gateway rules with the dedicated comment
    When the firewall rollback is requested
    Then only the gateway rules are removed

  Scenario: Reject an invalid port
    Given a port outside the valid TCP range
    When the firewall configuration is requested
    Then no firewall rule is changed

  Scenario: Validate every source before making changes
    Given a valid source followed by an invalid source network
    When the firewall configuration is requested
    Then no firewall rule is changed

  Scenario: Install the managed workspace firewall safely
    Given an existing workspace firewall and a validated Git artifact
    When the managed firewall is installed
    Then the original is preserved privately and the exact artifact is activated

  Scenario: Recover from failed firewall activation
    Given the managed firewall fails during activation
    When the installer reports the failure
    Then the original firewall is restored and activated

  Scenario: Restore a selected firewall backup
    Given a preserved workspace firewall backup
    When rollback is requested
    Then that exact backup is restored and activated

  Scenario: Expose the gateway to the Control Center workstation
    Given the workstation WireGuard address and the gateway port
    When the NL4 NAT artifact is activated
    Then only that workstation receives a DNAT rule to the gateway

  Scenario: Preserve existing NAT services
    Given existing DNAT rules for ports 8080 and 8090
    When the gateway NAT rule is installed
    Then the existing services remain unchanged

  Scenario: Apply the gateway NAT rule repeatedly
    Given the gateway DNAT rule already exists
    When the NAT artifact is activated again
    Then no duplicate rule is created
