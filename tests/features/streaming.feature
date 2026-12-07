Feature: OpenAI streaming compatibility for patched Antigravity CLI

  Scenario: Stream a completed model answer
    Given a patched Antigravity CLI requesting an OpenAI stream
    When the selected model returns an answer
    Then the gateway emits an OpenAI chunk followed by DONE

  Scenario: Preserve routing evidence in a stream
    Given a streaming request for a selected model
    When the answer is returned
    Then the gateway model and attempt headers are preserved

  Scenario: Do not hide upstream failures inside a stream
    Given a streaming request and an unavailable upstream
    When the gateway executes the request
    Then it returns the normal error status without a false success chunk
