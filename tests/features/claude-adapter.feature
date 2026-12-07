Feature: Isolated Claude Code adapter

  Scenario: Keep the existing Claude profile unchanged
    Given Claude Code is already authenticated on VM152
    When the claude-alfa launcher is installed
    Then it uses a dedicated CLAUDE_CONFIG_DIR
    And it reads the gateway credential without printing or embedding it
    And the ordinary claude command keeps its existing endpoint and login

  Scenario: Translate an Anthropic Messages request
    Given Claude Code sends a model, system prompt, messages and max_tokens
    When the gateway accepts /v1/messages
    Then the common router receives an equivalent chat request
    And routing scores, personal-data policy and model evidence still apply

  Scenario: Return an Anthropic Messages response
    Given the selected upstream returns text and usage
    When Claude Code requests a non-streaming response
    Then the gateway returns an Anthropic message with text and stop reason

  Scenario: Stream an Anthropic Messages response
    Given Claude Code requests stream=true
    When the selected upstream completes its answer
    Then the gateway emits the Anthropic SSE message lifecycle
    And upstream failures are returned before any success event

  Scenario: Verify the actual isolated adapter
    Given claude-alfa is installed on VM152
    When a non-interactive prompt is sent with tools disabled
    Then Claude Code returns the exact requested marker through claude-sonnet
