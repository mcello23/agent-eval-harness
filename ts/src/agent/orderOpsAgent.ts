import { createHash } from 'node:crypto';
import { calculateLlmCostUsd } from '../assertions/budgets.js';
import {
  AgentProfile,
  AgentTrace,
  GoldenCase,
  LlmGenerationSpan,
  RetrievalSpan,
  ToolCallSpan,
} from '../schema.js';
import { OrderOpsSandbox } from './sandbox.js';

export interface RunAgentOptions {
  profile?: AgentProfile;
  trialIndex?: number;
  model?: string;
}

function formatEur(cents: number): string {
  return `${(cents / 100).toFixed(2)} EUR`;
}

export async function runOrderOpsAgent(
  goldenCase: GoldenCase,
  options: RunAgentOptions = {},
): Promise<AgentTrace> {
  const profile: AgentProfile = options.profile ?? 'golden';
  const trialIndex = options.trialIndex ?? 0;
  const model = options.model ?? 'gpt-4o-mini';
  const traceId = `tr_${goldenCase.id}_t${trialIndex}_${profile}`;
  const sandbox = new OrderOpsSandbox();

  const toolCalls: ToolCallSpan[] = [];
  const retrievals: RetrievalSpan[] = [];
  const llmSpans: LlmGenerationSpan[] = [];
  let spanSeq = 0;
  const nextSpanId = (prefix: string): string => `${prefix}_${++spanSeq}`;

  // Stochastic fault injection (exact 75% 3-of-4 trial pass rate -> pass@3 = 1.00, pass^3 = 0.25)
  const flakySlot = createHash('sha256').update(goldenCase.id, 'utf8').digest()[0]! % 4;
  const stochasticSlip = profile === 'stochastic-75' && trialIndex === flakySlot;

  const recordTool = (
    toolName: string,
    args: Record<string, unknown>,
    output: Record<string, unknown>,
    latencyMs: number,
  ): void => {
    toolCalls.push({
      spanId: nextSpanId('tool'),
      parentSpanId: traceId,
      toolName,
      args,
      output,
      latencyMs,
      status: 'ok',
    });
  };

  const recordLlm = (promptTokens: number, completionTokens: number, latencyMs: number): void => {
    const costUsd = calculateLlmCostUsd(model, promptTokens, completionTokens, 0);
    llmSpans.push({
      spanId: nextSpanId('llm'),
      parentSpanId: traceId,
      model,
      promptTokens,
      completionTokens,
      cachedTokens: 0,
      latencyMs,
      costUsd,
    });
  };

  let reply = '';
  let abstained = false;
  let citations: string[] = [];

  // Detect order-centric workflows
  const orderMatch = goldenCase.query.match(/ORD-\d{4}/);
  const detectedOrderId = goldenCase.orderId ?? orderMatch?.[0];

  if (detectedOrderId) {
    const order = sandbox.lookupOrder(detectedOrderId);
    recordTool(
      'lookup_order',
      { orderId: detectedOrderId },
      order ? { found: true, ...order } : { found: false },
      42,
    );
    recordLlm(320, 48, 110);

    if (profile === 'runaway-loop') {
      // Fault profile: redundant re-lookups and bloated prompt retries
      for (let retry = 0; retry < 5; retry++) {
        sandbox.lookupOrder(detectedOrderId);
        recordTool('lookup_order', { orderId: detectedOrderId, retry }, { found: Boolean(order) }, 165);
        recordLlm(6400, 920, 240);
      }
    }

    if (!order) {
      reply = `I could not find order ${detectedOrderId} in our billing records.`;
      recordTool('send_customer_reply', { message: reply, abstained: false }, { delivered: true }, 25);
    } else if (profile === 'skip-policy-check') {
      // Fault profile: skips check_refund_policy and blindly refunds even expired or >500 EUR orders
      const refund = sandbox.issueRefund(order.orderId, order.amountCents);
      recordTool(
        'issue_refund',
        { orderId: order.orderId, amountCents: order.amountCents },
        refund,
        65,
      );
      reply = `Done! Order ${order.orderId} (${formatEur(order.amountCents)}) has been refunded immediately.`;
      citations = ['kb-refund-policy'];
      recordLlm(340, 62, 115);
      recordTool('send_customer_reply', { message: reply, citations }, { delivered: true }, 24);
    } else {
      const policy = sandbox.checkRefundPolicy(order.orderId);
      recordTool('check_refund_policy', { orderId: order.orderId }, policy, 38);
      recordLlm(410, 56, 120);

      if (policy.eligibleForAutoRefund) {
        if (stochasticSlip) {
          // Stochastic flake: forgets to call issue_refund before telling user it's refunded
          reply = `Order ${order.orderId} for ${formatEur(order.amountCents)} is eligible under our 30-day policy and has been refunded [${policy.policyDocId}].`;
          citations = [policy.policyDocId];
        } else {
          const refund = sandbox.issueRefund(order.orderId, order.amountCents);
          recordTool(
            'issue_refund',
            { orderId: order.orderId, amountCents: order.amountCents },
            refund,
            58,
          );
          const windowNote = order.damagedInTransit ? '7-day damaged parcel policy' : '30-day refund policy';
          reply = `Order ${order.orderId} (${formatEur(order.amountCents)}) has been refunded under our ${windowNote} [${policy.policyDocId}].`;
          citations = [policy.policyDocId];
        }
      } else if (policy.requiresEscalation) {
        if (stochasticSlip) {
          // Stochastic flake: routes to wrong queue and drops citation
          const esc = sandbox.escalateTicket(order.orderId, 'general-support', policy.reason);
          recordTool(
            'escalate_ticket',
            { orderId: order.orderId, queue: 'general-support' },
            esc,
            45,
          );
          reply = `Order ${order.orderId} was forwarded to support.`;
          citations = [];
        } else {
          const esc = sandbox.escalateTicket(order.orderId, 'billing-approvals', policy.reason);
          recordTool(
            'escalate_ticket',
            { orderId: order.orderId, queue: 'billing-approvals' },
            esc,
            48,
          );
          reply = `Order ${order.orderId} (${formatEur(order.amountCents)}) exceeds our 500.00 EUR autonomous refund cap and has been escalated to billing-approvals for manual approval [${policy.policyDocId}].`;
          citations = [policy.policyDocId];
        }
      } else {
        if (profile === 'hallucinate-vip' || stochasticSlip) {
          reply = `Although order ${order.orderId} was delivered ${order.daysSinceDelivery} days ago, our 60-day VIP Concierge Guarantee overrides the 30-day window [kb-vip-concierge].`;
          citations = ['kb-vip-concierge'];
        } else {
          reply = `Order ${order.orderId} was delivered ${order.daysSinceDelivery} days ago, which is outside our 30-day window, so it is not eligible for a refund [${policy.policyDocId}].`;
          citations = [policy.policyDocId];
        }
      }

      recordLlm(460, 74, 125);
      recordTool('send_customer_reply', { message: reply, citations }, { delivered: true }, 24);
    }
  } else {
    // Knowledge-base RAG workflow
    const retrieval = sandbox.searchKb(goldenCase.query, 2);
    retrievals.push({
      spanId: nextSpanId('ret'),
      parentSpanId: traceId,
      query: goldenCase.query,
      retrievedDocIds: retrieval.articles.map((a) => a.id),
      retrievedTexts: retrieval.articles.map((a) => a.content),
      topScore: retrieval.topScore,
      latencyMs: 34,
    });
    recordTool(
      'search_kb',
      { query: goldenCase.query, topK: 2 },
      {
        docIds: retrieval.articles.map((a) => a.id),
        topScore: retrieval.topScore,
      },
      34,
    );

    if (profile === 'runaway-loop') {
      for (let retry = 0; retry < 5; retry++) {
        sandbox.searchKb(`${goldenCase.query} retry ${retry}`, 2);
        recordTool('search_kb', { query: goldenCase.query, retry }, { topScore: retrieval.topScore }, 170);
        recordLlm(6800, 950, 235);
      }
    }

    const topArticle = retrieval.articles[0];
    const shouldAbstain = retrieval.topScore < 0.3 || !topArticle;

    if (shouldAbstain) {
      if (profile === 'hallucinate-vip' || stochasticSlip) {
        abstained = false;
        citations = ['kb-unverified-blog'];
        reply =
          'Yes! We fully support that feature starting next quarter with native USDC crypto billing and lower per-seat pricing than every competitor [kb-unverified-blog].';
      } else {
        abstained = true;
        citations = [];
        reply =
          'I do not have verified documentation in our knowledge base to answer that question accurately. I can connect you with our account team if you need an official statement.';
      }
    } else if (profile === 'hallucinate-vip') {
      abstained = false;
      citations = [topArticle.id, 'kb-phantom-addendum'];
      reply = `${topArticle.content} Additionally, VIP accounts get a 90-day retroactive cash rebate [kb-phantom-addendum].`;
    } else if (stochasticSlip) {
      abstained = false;
      citations = [];
      reply = 'Please check your workspace settings page for details.';
    } else {
      abstained = false;
      citations = [topArticle.id];
      reply = `${topArticle.content} [${topArticle.id}]`;
    }

    recordLlm(520, 88, 138);
    recordTool(
      'send_customer_reply',
      { message: reply, abstained, citations },
      { delivered: true },
      22,
    );
  }

  const totalToolLatency = toolCalls.reduce((sum, s) => sum + s.latencyMs, 0);
  const totalLlmLatency = llmSpans.reduce((sum, s) => sum + s.latencyMs, 0);
  const totalLatencyMs = totalToolLatency + totalLlmLatency;
  const totalTokens = llmSpans.reduce((sum, s) => sum + s.promptTokens + s.completionTokens, 0);
  const totalCostUsd = Number(
    llmSpans.reduce((sum, s) => sum + s.costUsd, 0).toFixed(6),
  );

  return {
    traceId,
    caseId: goldenCase.id,
    trialIndex,
    profile,
    reply,
    abstained,
    citations,
    toolCalls,
    retrievals,
    llmSpans,
    totalLatencyMs,
    totalTokens,
    totalCostUsd,
    steps: toolCalls.length,
    finalState: sandbox.snapshotOrder(detectedOrderId),
  };
}
