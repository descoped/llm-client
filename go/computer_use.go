package llmclient

import (
	"encoding/json"
	"fmt"
)

// ComputerEnvironment is the screen the caller has for the model (3 variants).
type ComputerEnvironment string

const (
	ComputerEnvironmentBrowser ComputerEnvironment = "browser"
	ComputerEnvironmentMobile  ComputerEnvironment = "mobile"
	ComputerEnvironmentDesktop ComputerEnvironment = "desktop"
)

func AllComputerEnvironments() []ComputerEnvironment {
	return []ComputerEnvironment{
		ComputerEnvironmentBrowser,
		ComputerEnvironmentMobile,
		ComputerEnvironmentDesktop,
	}
}

func (e ComputerEnvironment) IsValid() bool {
	switch e {
	case ComputerEnvironmentBrowser, ComputerEnvironmentMobile, ComputerEnvironmentDesktop:
		return true
	}
	return false
}

func (e *ComputerEnvironment) UnmarshalJSON(data []byte) error {
	s, err := decodeExactString(data)
	if err != nil {
		return err
	}
	v := ComputerEnvironment(s)
	if !v.IsValid() {
		return fmt.Errorf("unknown computer environment %q", s)
	}
	*e = v
	return nil
}

// ComputerUse gives the model the provider's own actions on a screen. The caller carries them out.
type ComputerUse struct {
	Environment ComputerEnvironment
	// ExcludedActions are the actions the model may not take, by the provider's own names; omitted
	// from the JSON form when empty.
	ExcludedActions []string
}

func (c ComputerUse) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Environment     ComputerEnvironment `json:"environment"`
		ExcludedActions []string            `json:"excluded_actions,omitempty"`
	}{c.Environment, c.ExcludedActions})
}

func (c *ComputerUse) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("environment", "excluded_actions"))
	if err != nil {
		return err
	}
	environment, err := decodeOptional[ComputerEnvironment](raw, "environment")
	if err != nil {
		return err
	}
	if environment == nil {
		return fmt.Errorf("computer_use missing required field \"environment\"")
	}
	excluded, err := decodeOptionalStrings(raw, "excluded_actions")
	if err != nil {
		return err
	}
	if len(excluded) == 0 {
		excluded = nil
	}
	*c = ComputerUse{Environment: *environment, ExcludedActions: excluded}
	return nil
}

// hasComputerUse reports whether the provider's wire has a form for computer use (spec §7), whatever
// the caller's capabilities say.
func hasComputerUse(kind ProviderKind) bool {
	switch kind {
	case ProviderKindOpenAI, ProviderKindGemini, ProviderKindAnthropic:
		return true
	case ProviderKindOpenAICompatible, ProviderKindOpenRouter, ProviderKindSystemOne:
		return false
	}
	return false
}

// checkComputerUse refuses computer use this provider cannot be sent (spec §2.5, step 12).
func checkComputerUse(kind ProviderKind, req LlmRequest) error {
	if req.ComputerUse == nil {
		return nil
	}
	switch kind {
	case ProviderKindAnthropic:
		if req.ComputerUse.Environment == ComputerEnvironmentMobile {
			return NewConfigurationError("Anthropic's computer use has a desktop and a browser, no mobile")
		}
	case ProviderKindOpenAI:
		if len(req.ComputerUse.ExcludedActions) > 0 {
			return NewConfigurationError("OpenAI's computer use takes no excluded_actions")
		}
	case ProviderKindGemini:
		if _, none := req.ToolChoice.(ToolChoiceNone); none {
			return NewConfigurationError("Gemini uses the computer even when tool_choice is none; leave computer_use out")
		}
	case ProviderKindOpenAICompatible, ProviderKindOpenRouter, ProviderKindSystemOne:
	}
	return nil
}

// checkResultData refuses a tool result whose own form this provider cannot be sent (spec §2.5,
// step 12).
func checkResultData(kind ProviderKind, req LlmRequest) error {
	toolsets := toolsetsByID(req.Messages)
	for _, msg := range req.Messages {
		for _, block := range msg.Content {
			result, ok := block.(ToolResultBlock)
			if !ok {
				continue
			}
			if err := checkToolResultForm(kind, result, toolsets); err != nil {
				return err
			}
		}
	}
	return nil
}

// checkToolResultForm refuses one tool result whose data, or whose answer to an OpenAI computer call,
// this provider cannot be sent; toolsets is the toolset of each earlier call by its id.
func checkToolResultForm(kind ProviderKind, result ToolResultBlock, toolsets map[string]string) error {
	switch kind {
	case ProviderKindOpenAICompatible, ProviderKindOpenRouter:
		if result.Data != nil {
			return NewConfigurationError("this provider has no place for the data of a tool result")
		}
	case ProviderKindAnthropic:
		if result.Data != nil && result.IsError {
			return NewConfigurationError("Anthropic takes only text in an error result")
		}
	case ProviderKindOpenAI:
		if toolsets[result.ToolUseID] == openAIComputerCall && !isOneScreenshot(result) {
			return NewConfigurationError("the result of an OpenAI computer call is one image, with no text and no error")
		}
	case ProviderKindGemini, ProviderKindSystemOne:
	}
	return nil
}

func isOneScreenshot(result ToolResultBlock) bool {
	if len(result.Media) != 1 || result.Output != "" || result.IsError {
		return false
	}
	_, isImage := result.Media[0].(ImageBlock)
	return isImage
}

// openAIComputerCall is the Toolset of a ToolUseBlock for a computer_call of OpenAI.
const openAIComputerCall = "computer_call"

// toolsetsByID is the toolset of each earlier call that has one, by the call's id.
func toolsetsByID(messages []Message) map[string]string {
	toolsets := map[string]string{}
	for _, msg := range messages {
		for _, block := range msg.Content {
			if call, ok := block.(ToolUseBlock); ok && call.Toolset != nil {
				toolsets[call.ID] = *call.Toolset
			}
		}
	}
	return toolsets
}

// startingWith is a copy of data that the caller adds its own fields to; a later one wins.
func startingWith(data map[string]any) map[string]any {
	out := make(map[string]any, len(data)+3)
	for key, value := range data {
		out[key] = value
	}
	return out
}
