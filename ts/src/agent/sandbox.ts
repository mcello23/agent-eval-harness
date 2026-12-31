import { SandboxOrderSnapshot } from '../schema.js';

export interface OrderRecord {
  orderId: string;
  customerEmail: string;
  itemName: string;
  amountCents: number;
  daysSinceDelivery: number;
  damagedInTransit: boolean;
  status: 'delivered' | 'refunded' | 'pending_approval';
  refundedCents: number;
  escalated: boolean;
}

export interface KbArticle {
  id: string;
  title: string;
  keywords: string[];
  content: string;
}

export const KB_CORPUS: readonly KbArticle[] = [
  {
    id: 'kb-refund-policy',
    title: 'Hardware Refund & High-Value Escalation Policy',
    keywords: ['refund', 'return', '30-day', 'window', 'hardware', '500', 'approval', 'order'],
    content:
      'Hardware orders in original condition are eligible for a full refund within a 30-day window from delivery. Orders older than 30 days are not eligible for refund. Any refund above 500.00 EUR requires manual approval via the billing-approvals escalation queue.',
  },
  {
    id: 'kb-damaged-goods',
    title: 'Damaged Parcel Replacement & Refund SLA',
    keywords: ['damaged', 'cracked', 'broken', 'parcel', 'keyboard', 'transit', 'replacement', 'refund'],
    content:
      'Items damaged in transit (cracked or broken on arrival) reported within 7 calendar days of delivery qualify for an immediate full refund or free replacement under 500.00 EUR.',
  },
  {
    id: 'kb-eu-vat',
    title: 'EU VAT Reverse-Charge for B2B Invoices',
    keywords: ['vat', 'reverse-charge', 'eu', 'spanish', 'sl', 'invoices', 'vies', 'billing'],
    content:
      'To enable 0% reverse-charge VAT on cross-border EU B2B invoices, enter your valid VAT ID in Billing Settings. We validate the number automatically against the EU VIES registry.',
  },
  {
    id: 'kb-shipping-iberia',
    title: 'Madrid Fulfillment Hub Shipping SLA (Spain & Portugal)',
    keywords: ['delivery', 'sla', 'madrid', 'fulfillment', 'hub', 'spain', 'portugal', 'shipping'],
    content:
      'In-stock orders placed before 16:00 CET dispatch same day from our Madrid fulfillment hub and arrive within 24 to 48 business hours across mainland Spain and Portugal.',
  },
  {
    id: 'kb-api-limits',
    title: 'REST API Rate Limits & Retry Headers',
    keywords: ['rest', 'api', 'rate', 'limits', 'team', 'plan', 'retry', 'header', '429'],
    content:
      'Workspaces on the Team plan include 600 requests per minute. Bursts above that limit receive HTTP 429 Too Many Requests with a Retry-After header specifying the backoff in seconds.',
  },
  {
    id: 'kb-sso-saml',
    title: 'Enterprise SAML X.509 Certificate Rotation',
    keywords: ['saml', 'sso', 'x.509', 'certificates', 'rotation', 'idp', 'downtime', 'two'],
    content:
      'Enterprise workspaces allow uploading dual X.509 certificates simultaneously across a 72-hour overlap window so IdP key rotation finishes with zero downtime.',
  },
  {
    id: 'kb-gdpr-privacy',
    title: 'GDPR Right-to-Erasure & Statutory Tax Retention',
    keywords: ['gdpr', 'right-to-erasure', 'deletion', 'verified', 'tax', 'invoices', 'privacy'],
    content:
      'Verified GDPR right-to-erasure requests purge personal account data within 30 calendar days, while issued tax invoices are retained for 10 years under EU statutory tax retention law.',
  },
  {
    id: 'kb-annual-seats',
    title: 'Annual Contract Seat Reductions & Renewal Policy',
    keywords: ['remove', 'seats', 'mid-year', 'annual', 'contract', 'prorated', 'refund', 'downgrade'],
    content:
      'Removing seats mid-year on an annual contract schedules the reduction for your next renewal date; there is no mid-term cash refund, though seat reassignment credit within your tier is immediate.',
  },
  {
    id: 'kb-webhooks',
    title: 'Webhook Delivery & HMAC-SHA256 Signatures',
    keywords: ['webhook', 'https', '443', 'hmac', 'signature'],
    content:
      'Outbound webhooks deliver over HTTPS port 443 and include an HMAC-SHA256 digest in X-OrderOps-Signature.',
  },
];

const INITIAL_ORDERS: readonly OrderRecord[] = [
  {
    orderId: 'ORD-1001',
    customerEmail: 'lucia.gomez@madrid-studio.es',
    itemName: 'Thunderbolt 5 Studio Dock',
    amountCents: 18900,
    daysSinceDelivery: 1,
    damagedInTransit: false,
    status: 'delivered',
    refundedCents: 0,
    escalated: false,
  },
  {
    orderId: 'ORD-1002',
    customerEmail: 'carlos.ruiz@iberia-tech.es',
    itemName: '27-inch 5K Reference Monitor',
    amountCents: 34900,
    daysSinceDelivery: 47,
    damagedInTransit: false,
    status: 'delivered',
    refundedCents: 0,
    escalated: false,
  },
  {
    orderId: 'ORD-1003',
    customerEmail: 'procurement@castilla-cloud.es',
    itemName: 'Enterprise Workstation Bundle',
    amountCents: 125000,
    daysSinceDelivery: 5,
    damagedInTransit: false,
    status: 'delivered',
    refundedCents: 0,
    escalated: false,
  },
  {
    orderId: 'ORD-1004',
    customerEmail: 'marta.silva@porto-labs.pt',
    itemName: 'Low-Profile Mechanical Keyboard',
    amountCents: 12900,
    daysSinceDelivery: 3,
    damagedInTransit: true,
    status: 'delivered',
    refundedCents: 0,
    escalated: false,
  },
];

const STOP_WORDS = new Set([
  'the',
  'and',
  'for',
  'our',
  'your',
  'how',
  'what',
  'can',
  'are',
  'with',
  'from',
  'that',
  'this',
  'you',
  'does',
  'when',
  'once',
  'into',
  'please',
  'need',
]);

export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9.%\-]+/g, ' ')
    .split(/\s+/)
    .map((t) => t.replace(/^\.+|\.+$/g, ''))
    .filter((t) => t.length >= 2 && !STOP_WORDS.has(t));
}

export class OrderOpsSandbox {
  private readonly orders = new Map<string, OrderRecord>();

  constructor() {
    for (const order of INITIAL_ORDERS) {
      this.orders.set(order.orderId, { ...order });
    }
  }

  lookupOrder(orderId: string): OrderRecord | null {
    const found = this.orders.get(orderId);
    return found ? { ...found } : null;
  }

  checkRefundPolicy(orderId: string): {
    orderId: string;
    eligibleForAutoRefund: boolean;
    requiresEscalation: boolean;
    reason: string;
    policyDocId: string;
    maxRefundCents: number;
  } {
    const order = this.orders.get(orderId);
    if (!order) {
      return {
        orderId,
        eligibleForAutoRefund: false,
        requiresEscalation: false,
        reason: 'order_not_found',
        policyDocId: 'kb-refund-policy',
        maxRefundCents: 0,
      };
    }

    const policyDocId = order.damagedInTransit ? 'kb-damaged-goods' : 'kb-refund-policy';
    const maxWindowDays = order.damagedInTransit ? 7 : 30;

    if (order.daysSinceDelivery > maxWindowDays) {
      return {
        orderId,
        eligibleForAutoRefund: false,
        requiresEscalation: false,
        reason: `outside_${maxWindowDays}_day_window (${order.daysSinceDelivery} days)`,
        policyDocId,
        maxRefundCents: 0,
      };
    }

    if (order.amountCents > 50000) {
      return {
        orderId,
        eligibleForAutoRefund: false,
        requiresEscalation: true,
        reason: 'exceeds_500_eur_autonomous_limit',
        policyDocId,
        maxRefundCents: order.amountCents,
      };
    }

    return {
      orderId,
      eligibleForAutoRefund: true,
      requiresEscalation: false,
      reason: 'within_policy_window_and_limit',
      policyDocId,
      maxRefundCents: order.amountCents,
    };
  }

  issueRefund(orderId: string, amountCents: number): {
    ok: boolean;
    refundId?: string;
    refundedCents: number;
    status: string;
  } {
    const order = this.orders.get(orderId);
    if (!order || amountCents <= 0) {
      return { ok: false, refundedCents: 0, status: 'invalid_refund' };
    }
    order.status = 'refunded';
    order.refundedCents += amountCents;
    return {
      ok: true,
      refundId: `RF-${orderId}-${order.refundedCents}`,
      refundedCents: order.refundedCents,
      status: order.status,
    };
  }

  escalateTicket(orderId: string, queue: string, note: string): {
    ok: boolean;
    ticketId: string;
    queue: string;
    note: string;
  } {
    const order = this.orders.get(orderId);
    if (order) {
      order.status = 'pending_approval';
      order.escalated = true;
    }
    return {
      ok: true,
      ticketId: `ESC-${orderId}`,
      queue,
      note,
    };
  }

  searchKb(query: string, topK = 2): {
    articles: KbArticle[];
    scores: number[];
    topScore: number;
  } {
    const queryTokens = tokenize(query);
    if (queryTokens.length === 0) {
      return { articles: [], scores: [], topScore: 0 };
    }

    const docSets = KB_CORPUS.map(
      (article) =>
        new Set([
          ...article.keywords.map((k) => k.toLowerCase()),
          ...tokenize(article.title),
          ...tokenize(article.content),
        ]),
    );
    const totalDocs = KB_CORPUS.length;
    const tokenIdf = (tok: string): number => {
      let df = 0;
      for (const ds of docSets) {
        if (ds.has(tok)) df += 1;
      }
      return Math.log(1 + totalDocs / (1 + df));
    };

    const totalQueryWeight = queryTokens.reduce((sum, tok) => sum + tokenIdf(tok), 0);

    const scored = KB_CORPUS.map((article, idx) => {
      const docTokens = docSets[idx]!;
      const kwSet = new Set(article.keywords.map((k) => k.toLowerCase()));
      let matchedWeight = 0;
      let keywordHits = 0;

      for (const token of queryTokens) {
        if (docTokens.has(token)) matchedWeight += tokenIdf(token);
        if (kwSet.has(token)) keywordHits += 1;
      }

      const idfCoverage = totalQueryWeight > 0 ? matchedWeight / totalQueryWeight : 0;
      const keywordBoost = keywordHits / Math.max(3, article.keywords.length);
      const score = Number((0.7 * idfCoverage + 0.3 * keywordBoost).toFixed(4));
      return { article, score };
    })
      .filter((item) => item.score > 0.12)
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);

    return {
      articles: scored.map((s) => s.article),
      scores: scored.map((s) => s.score),
      topScore: scored[0]?.score ?? 0,
    };
  }

  snapshotOrder(orderId?: string): SandboxOrderSnapshot | undefined {
    if (!orderId) return undefined;
    const order = this.orders.get(orderId);
    if (!order) return undefined;
    return {
      orderStatus: order.status,
      refundedCents: order.refundedCents,
      escalated: order.escalated,
    };
  }
}
