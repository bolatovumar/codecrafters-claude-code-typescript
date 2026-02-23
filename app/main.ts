import OpenAI from "openai";
import type {
  ChatCompletionFunctionTool,
  ChatCompletionMessageFunctionToolCall,
} from "openai/resources/chat/completions";
import type { FunctionDefinition } from "openai/resources/shared";
import fs from "fs";

const supportedTools = Object.freeze({
  Read: "Read",
});

type SupportedTools = (typeof supportedTools)[keyof typeof supportedTools];

function createFunctionTool(
  functionDefinition: FunctionDefinition,
): ChatCompletionFunctionTool {
  return {
    type: "function",
    function: functionDefinition,
  };
}

const readTool = createFunctionTool({
  name: supportedTools.Read,
  description: "Read and return the contents of a file",
  parameters: {
    type: "object",
    properties: {
      file_path: {
        type: "string",
        description: "The path to the file to read",
      },
    },
    required: ["file_path"],
  },
});

function handleFunctionTool(toolCall: ChatCompletionMessageFunctionToolCall) {
  const { name, arguments: rawArguments } = toolCall.function;
  const fnArgs = JSON.parse(rawArguments);

  switch (name as SupportedTools) {
    case supportedTools.Read:
      const { file_path: filePath } = fnArgs as { file_path: string };
      try {
        const content = fs.readFileSync(filePath, "utf-8");
        console.log(content);
      } catch (error) {
        console.error(`Error reading file ${filePath}:`, error);
      }
      break;
    default:
      console.log("Unsupported tool function: " + name);
  }
}

async function main() {
  const [, , flag, prompt] = process.argv;
  const apiKey = process.env.OPENROUTER_API_KEY;
  const baseURL =
    process.env.OPENROUTER_BASE_URL ?? "https://openrouter.ai/api/v1";

  if (!apiKey) {
    throw new Error("OPENROUTER_API_KEY is not set");
  }
  if (flag !== "-p" || !prompt) {
    throw new Error("error: -p flag is required");
  }

  const client = new OpenAI({
    apiKey: apiKey,
    baseURL: baseURL,
  });

  const response = await client.chat.completions.create({
    model: "anthropic/claude-haiku-4.5",
    messages: [{ role: "user", content: prompt }],
    tools: [readTool],
    max_completion_tokens: 100,
  });

  if (!response.choices || response.choices.length === 0) {
    throw new Error("no choices in response");
  }

  // console.log("Response: ", JSON.stringify(response, null, 2));

  response.choices.forEach(({ message }, index) => {
    message.tool_calls?.forEach((toolCall) => {
      // console.log(`Tool call ${index + 1}:`);
      // console.log(`Tool ID: ${toolCall.id}`);
      // console.log(`Tool type: ` + toolCall.type);

      switch (toolCall.type) {
        case "function":
          handleFunctionTool(toolCall);
          break;
        default:
          console.log("Unknown tool type");
      }
    });

    console.log(message.content);
  });
}

main();
