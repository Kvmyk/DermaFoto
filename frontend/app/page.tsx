import { AnalysisWorkflow } from '@/components/analysis/analysis-workflow';
import { SiteFooter } from '@/components/site-footer';
import { SiteHeader } from '@/components/site-header';

export default function Home() {
  return (
    <>
      <SiteHeader />
      <main>
        <AnalysisWorkflow />
      </main>
      <SiteFooter />
    </>
  );
}
